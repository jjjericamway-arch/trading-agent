
# -*- coding: utf-8 -*-
"""
Trading Agent 回測引擎第一版

功能：
1. 讀取 universe.json 與 watchlist.json，合併股票清單。
2. 下載最近三年歷史日線行情。
3. 沿用 analyze.py 的五項技術評分規則。
4. 收盤產生訊號，下一交易日開盤執行。
5. 分別計算台股、美股交易成本。
6. 比較策略與買進持有績效。
7. 輸出 JSON 報告與 CSV 交易明細。

注意：
- 本程式不會自動下單。
- 台股、美股各自使用本幣計算本金。
- 回測結果不代表未來績效。
"""

import json
import math
from pathlib import Path
from datetime import datetime, timedelta, timezone

import pandas as pd
import yfinance as yf


# ============================================================
# 一、路徑與設定
# ============================================================

ROOT = Path(__file__).resolve().parent
CONFIG_FILE = ROOT / "backtest_config.json"


def load_json(path):
    """讀取 JSON 檔案。"""
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


# ============================================================
# 二、股票清單整理
# ============================================================

def get_symbols(universe, watchlist):
    """合併 universe 與 watchlist，並依 ticker 去重。"""
    symbols = []

    # 讀取 universe.json 四個市場分類。
    for category in universe.get("markets", {}).values():
        symbols.extend(category.get("symbols", []))

    # 讀取 watchlist.json。
    for item in watchlist.get("watchlist", []):
        ticker = item.get("ticker")
        if ticker:
            symbols.append(ticker)

    # 保留原始順序並去除重複代號。
    return list(dict.fromkeys(
        str(symbol).strip().upper()
        for symbol in symbols
        if str(symbol).strip()
    ))


def classify_symbol(ticker, universe, config):
    """辨識市場及商品類型。"""

    bond_etfs = set(
        config["symbols"].get("taiwan_bond_etfs", [])
    )

    # 債券 ETF 獨立分類。
    if ticker in bond_etfs:
        return "taiwan", "bond_etf"

    for category, details in universe.get("markets", {}).items():

        if ticker not in details.get("symbols", []):
            continue

        if category.startswith("tw_"):
            asset_type = "etf" if "etf" in category else "stock"
            return "taiwan", asset_type

        if category.startswith("us_"):
            asset_type = "etf" if "etf" in category else "stock"
            return "us", asset_type

    # 清單分類缺漏時，依代號格式作初步判斷。
    if ticker.endswith((".TW", ".TWO")):
        return "taiwan", "stock"

    return "us", "stock"


# ============================================================
# 三、技術指標計算
# ============================================================

def calculate_rsi(close, period=14):
    """
    使用 Wilder 平滑法計算 RSI。
    與目前 analyze.py 的計算方式保持一致。
    """
    delta = close.diff()

    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / period,
        min_periods=period,
        adjust=False
    ).mean()

    # 平均跌幅為零時，依原分析程式規則填入 RSI 100。
    rs = avg_gain / avg_loss.replace(0, float("nan"))

    rsi = 100 - (100 / (1 + rs))

    return rsi.fillna(100)


def calculate_indicators(data):
    """計算五項評分所需的技術指標。"""

    df = data.copy()

    close = df["Close"]
    volume = df["Volume"]

    # 移動平均線。
    df["SMA20"] = close.rolling(20).mean()
    df["SMA50"] = close.rolling(50).mean()

    # RSI。
    df["RSI14"] = calculate_rsi(close, 14)

    # MACD。
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_signal"] = df["MACD"].ewm(
        span=9,
        adjust=False
    ).mean()

    # 成交量均線。
    df["Volume20"] = volume.rolling(20).mean()

    # 前一交易日收盤價。
    df["PreviousClose"] = close.shift(1)

    return df


# ============================================================
# 四、五項技術評分
# ============================================================

def calculate_score(row):
    """完全沿用 analyze.py 的五項技術評分規則。"""

    required = [
        "Close",
        "SMA20",
        "SMA50",
        "RSI14",
        "MACD",
        "MACD_signal",
        "Volume",
        "Volume20",
        "PreviousClose"
    ]

    # 指標資料不足時不產生交易訊號。
    if any(pd.isna(row[column]) for column in required):
        return 0

    score = 0

    # 條件一：收盤價高於 SMA20。
    score += 1 if row["Close"] > row["SMA20"] else -1

    # 條件二：SMA20 高於 SMA50。
    score += 1 if row["SMA20"] > row["SMA50"] else -1

    # 條件三：MACD 高於 MACD 訊號線。
    score += 1 if row["MACD"] > row["MACD_signal"] else -1

    # 條件四：RSI 區間判斷。
    rsi = float(row["RSI14"])

    if 50 <= rsi <= 70:
        score += 1
    elif rsi >= 75:
        score -= 1

    # 條件五：成交量大於均量 1.5 倍，且收盤價上漲。
    if (
        row["Volume"] > row["Volume20"] * 1.5
        and row["Close"] > row["PreviousClose"]
    ):
        score += 1

    return score


# ============================================================
# 五、交易成本
# ============================================================

def calculate_cost(price, shares, side, market, asset_type, config):
    """計算手續費、交易稅及滑價。"""

    gross = price * shares

    slippage_rate = config["backtest"]["slippage_rate_per_side"]
    slippage = gross * slippage_rate

    # 台股成本。
    if market == "taiwan":

        rules = config["costs"]["taiwan"]

        if side == "buy":
            commission_rate = rules["commission_buy_rate"]
        else:
            commission_rate = rules["commission_sell_rate"]

        commission = (
            gross
            * commission_rate
            * rules.get("commission_discount", 1.0)
        )

        tax = 0

        # 台灣證交稅只在賣出時計算。
        if side == "sell":

            if asset_type == "bond_etf":
                tax_rate = rules["bond_etf_sell_tax_rate"]

            elif asset_type == "etf":
                tax_rate = rules["etf_sell_tax_rate"]

            else:
                tax_rate = rules["stock_sell_tax_rate"]

            tax = gross * tax_rate

        return commission + tax + slippage

    # 美股成本。
    rules = config["costs"]["us"]

    if side == "buy":
        commission_rate = rules["commission_buy_rate"]
    else:
        commission_rate = rules["commission_sell_rate"]

    commission = gross * commission_rate

    # SEC Section 31 費用僅在賣出時計算。
    sec_fee = 0

    if side == "sell":
        sec_fee = (
            gross
            * rules.get("sec_section_31_sell_rate", 0)
        )

    return commission + sec_fee + slippage


# ============================================================
# 六、歷史行情下載
# ============================================================

def download_history(ticker, start_date, end_date):
    """下載歷史日線，包含技術指標暖機資料。"""

    data = yf.download(
        ticker,
        start=start_date.isoformat(),
        end=(end_date + timedelta(days=1)).isoformat(),
        interval="1d",
        auto_adjust=True,
        actions=False,
        progress=False,
        threads=False
    )

    if data is None or data.empty:
        return pd.DataFrame()

    # 相容部分 yfinance 版本的多層欄位。
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required = ["Open", "Close", "Volume"]

    if any(column not in data.columns for column in required):
        return pd.DataFrame()

    return data[required].dropna().copy()


# ============================================================
# 七、單一股票回測
# ============================================================

def backtest_one(ticker, universe, config, start_date, end_date):
    """對單一標的執行完整回測。"""

    market, asset_type = classify_symbol(
        ticker,
        universe,
        config
    )

    warmup_days = config["backtest"]["warmup_calendar_days"]

    # 多下載暖機資料，避免 SMA50 等指標初期缺值。
    data = download_history(
        ticker,
        start_date - timedelta(days=warmup_days),
        end_date
    )

    if data.empty:
        return {
            "ticker": ticker,
            "status": "error",
            "error": "沒有取得歷史行情"
        }

    data = calculate_indicators(data)

    # 每個交易日計算評分。
    data["Score"] = data.apply(calculate_score, axis=1)

    # 正式回測區間。
    data = data.loc[
        (data.index.date >= start_date)
        & (data.index.date <= end_date)
    ].copy()

    if len(data) < 2:
        return {
            "ticker": ticker,
            "status": "error",
            "error": "有效交易日不足"
        }

    initial_capital = float(
        config["backtest"]["initial_capital_per_symbol"]
    )

    cash = initial_capital
    shares = 0.0
    position = None

    trades = []
    equity_records = []

   
    # 建立每日交易資料。
    rows = list(data.iterrows())

    # pending_action 儲存前一交易日收盤產生的訊號。
    # 下一交易日開盤才會執行。
    pending_action = None

    entry_threshold = config["backtest"]["entry_score_min"]
    exit_threshold = config["backtest"]["exit_score_max"]

    for index, (current_date, current_row) in enumerate(rows):

        # ====================================================
        # A. 先執行前一交易日收盤產生的訊號
        # ====================================================

        if pending_action is not None:

            execution_open = float(current_row["Open"])

            # ----------------------------
            # 執行買進
            # ----------------------------
            if pending_action == "buy" and shares == 0:

                if market == "taiwan":

                    # 台股以整張為單位計算可買股數。
                    lot_size = config["backtest"]["taiwan_lot_size"]

                    lot_cost = (
                        execution_open * lot_size
                        + calculate_cost(
                            execution_open,
                            lot_size,
                            "buy",
                            market,
                            asset_type,
                            config
                        )
                    )

                    quantity = (
                        math.floor(cash / lot_cost) * lot_size
                        if lot_cost > 0 else 0
                    )

                else:

                    # 美股允許小數股。
                    estimated_rate = (
                        config["backtest"]["slippage_rate_per_side"]
                        + config["costs"]["us"]["commission_buy_rate"]
                    )

                    quantity = cash / (
                        execution_open * (1 + estimated_rate)
                    )

                if quantity > 0:

                    entry_cost = calculate_cost(
                        execution_open,
                        quantity,
                        "buy",
                        market,
                        asset_type,
                        config
                    )

                    total_spent = (
                        execution_open * quantity + entry_cost
                    )

                    if total_spent <= cash + 1e-8:

                        cash -= total_spent
                        shares = float(quantity)

                        position = {
                            "entry_date": current_date,
                            "entry_price": execution_open,
                            "entry_cost": entry_cost
                        }

            # ----------------------------
            # 執行賣出
            # ----------------------------
            elif pending_action == "sell" and shares > 0:

                exit_cost = calculate_cost(
                    execution_open,
                    shares,
                    "sell",
                    market,
                    asset_type,
                    config
                )

                gross_proceeds = execution_open * shares
                net_proceeds = gross_proceeds - exit_cost

                entry_value = position["entry_price"] * shares

                pnl = (
                    net_proceeds
                    - entry_value
                    - position["entry_cost"]
                )

                invested = entry_value + position["entry_cost"]

                trades.append({
                    "ticker": ticker,
                    "market": market,
                    "asset_type": asset_type,
                    "entry_date": str(
                        pd.Timestamp(position["entry_date"]).date()
                    ),
                    "exit_date": str(
                        pd.Timestamp(current_date).date()
                    ),
                    "entry_price": position["entry_price"],
                    "exit_price": execution_open,
                    "shares": shares,
                    "pnl": pnl,
                    "return_pct": (
                        pnl / invested if invested else 0
                    ),
                    "entry_cost": position["entry_cost"],
                    "exit_cost": exit_cost,
                    "holding_days": (
                        pd.Timestamp(current_date)
                        - pd.Timestamp(position["entry_date"])
                    ).days
                })

                cash += net_proceeds
                shares = 0.0
                position = None

            # 已執行的訊號清除。
            pending_action = None

        # ====================================================
        # B. 當日收盤後計算資產價值
        # ====================================================

        close_price = float(current_row["Close"])

        # 只使用當日收盤後已知的持倉及現金計算資產。
        equity = cash + shares * close_price

        equity_records.append({
            "date": current_date,
            "equity": equity
        })

        # ====================================================
        # C. 使用當日收盤資料產生下一交易日訊號
        # ====================================================

        score = int(current_row["Score"])

        if shares == 0 and score >= entry_threshold:
            pending_action = "buy"

        elif shares > 0 and score <= exit_threshold:
            pending_action = "sell"

    # 回測結束時不執行最後一日收盤才產生的訊號。
    # 未平倉部位保留，並以最後收盤價估值。


    # ========================================================
    # 八、績效計算
    # ========================================================

    equity_df = pd.DataFrame(equity_records).set_index("date")

    final_equity = float(equity_df["equity"].iloc[-1])

    total_return = final_equity / initial_capital - 1

    # 最大回撤。
    peak = equity_df["equity"].cummax()

    drawdown = (
        equity_df["equity"] / peak
    ) - 1

    max_drawdown = float(drawdown.min())

    # 年化報酬率。
    elapsed_days = max(
        (equity_df.index[-1] - equity_df.index[0]).days,
        1
    )

    if final_equity > 0:
        cagr = (
            final_equity / initial_capital
        ) ** (365.25 / elapsed_days) - 1
    else:
        cagr = -1.0

    # 已完成交易的統計。
    trade_count = len(trades)

    wins = sum(
        1 for trade in trades
        if trade["pnl"] > 0
    )

    win_rate = (
        wins / trade_count
        if trade_count > 0 else 0
    )

    average_trade_return = (
        sum(trade["return_pct"] for trade in trades)
        / trade_count
        if trade_count > 0 else 0
    )

    total_trade_cost = sum(
        trade["entry_cost"] + trade["exit_cost"]
        for trade in trades
    )

    # ========================================================
    # 九、買進持有比較基準
    # ========================================================

  
    # ========================================================
    # 九、買進持有比較基準
    # ========================================================

    # 使用回測期間第一個交易日開盤價買進。
    first_open = float(data.iloc[0]["Open"])

    # 使用回測期間最後一個交易日收盤價估值。
    last_close = float(data.iloc[-1]["Close"])

    # 計算買進持有可購買的股數。
    if market == "taiwan":

        # 台股以整張為單位，買進成本也納入資金限制。
        lot_size = config["backtest"]["taiwan_lot_size"]

        one_lot_cost = (
            first_open * lot_size
            + calculate_cost(
                first_open,
                lot_size,
                "buy",
                market,
                asset_type,
                config
            )
        )

        benchmark_shares = (
            math.floor(initial_capital / one_lot_cost)
            * lot_size
            if one_lot_cost > 0 else 0
        )

    else:

        # 美股允許小數股，預先將買進成本納入股數計算。
        estimated_rate = (
            config["backtest"]["slippage_rate_per_side"]
            + config["costs"]["us"]["commission_buy_rate"]
        )

        benchmark_shares = (
            initial_capital / (first_open * (1 + estimated_rate))
            if first_open > 0 else 0
        )

    # 計算實際買進成本。
    benchmark_buy_cost = calculate_cost(
        first_open,
        benchmark_shares,
        "buy",
        market,
        asset_type,
        config
    )

    # 扣除買進本金及成本後，保留未使用現金。
    remaining_cash = (
        initial_capital
        - first_open * benchmark_shares
        - benchmark_buy_cost
    )

    # 避免浮點運算造成極小的負數。
    remaining_cash = max(0.0, remaining_cash)

    # 假設期末以最後收盤價賣出，計算賣出成本。
    benchmark_sell_cost = calculate_cost(
        last_close,
        benchmark_shares,
        "sell",
        market,
        asset_type,
        config
    )

    # 期末資產 = 剩餘現金 + 股票市值 - 假設賣出成本。
    benchmark_final = (
        remaining_cash
        + benchmark_shares * last_close
        - benchmark_sell_cost
    )

    # 計算買進持有總報酬率。
    benchmark_return = (
        benchmark_final / initial_capital - 1
        if benchmark_shares > 0 else 0
    )


    return {
        "ticker": ticker,
        "status": "ok",
        "market": market,
        "asset_type": asset_type,
        "initial_capital": initial_capital,
        "final_equity": final_equity,
        "total_return": total_return,
        "cagr": cagr,
        "max_drawdown": max_drawdown,
        "trade_count": trade_count,
        "win_rate": win_rate,
        "average_trade_return": average_trade_return,
        "total_completed_trade_costs": total_trade_cost,
        "completed_trade_cost_ratio": (
            total_trade_cost / initial_capital
        ),
        "benchmark_buy_hold_return": benchmark_return,
        "open_position_at_end": shares > 0,
        "open_position_shares": shares,
        "trades": trades
    }


# ============================================================
# 十、主程式與報告輸出
# ============================================================

def main():

    config = load_json(CONFIG_FILE)

    universe = load_json(
        ROOT / config["symbols"]["universe_file"]
    )

    watchlist = load_json(
        ROOT / config["symbols"]["watchlist_file"]
    )

    symbols = get_symbols(universe, watchlist)

    if not symbols:
        raise ValueError("股票清單為空，請檢查 JSON 設定。")

   # ========================================================
# 設定回測資料截止日
# ========================================================

# 保守排除當日尚未完成的日 K 資料。
# 使用 UTC 昨日作為截止日，避免盤中資料進入回測。
# 代價是可能少使用最近一個已完成交易日的行情。
# ========================================================
# 設定回測資料截止日
# ========================================================

# 排除當日尚未完成的日 K 資料。
# 使用 UTC 昨日作為回測截止日。
end_date = (
    datetime.now(timezone.utc).date()
    - timedelta(days=1)
)
)

    start_date = end_date - timedelta(
        days=365 * config["backtest"]["years"]
    )

    print("開始執行 Trading Agent 回測")
    print(f"回測期間：{start_date} 至 {end_date}")
    print(f"標的數量：{len(symbols)}")

    results = []
    all_trades = []

    for index, ticker in enumerate(symbols, start=1):

        print(f"[{index}/{len(symbols)}] 正在回測：{ticker}")

        try:
            result = backtest_one(
                ticker,
                universe,
                config,
                start_date,
                end_date
            )

        except Exception as error:

            result = {
                "ticker": ticker,
                "status": "error",
                "error": str(error)
            }

        results.append(result)

        all_trades.extend(
            result.get("trades", [])
        )

    successful = [
        item for item in results
        if item["status"] == "ok"
    ]

    # 各標的等權平均，只比較報酬率，不混合台幣與美元。
    if successful:

        summary = {
            "symbols_total": len(symbols),
            "symbols_success": len(successful),
            "symbols_failed": len(symbols) - len(successful),

            "equal_weight_average_total_return": (
                sum(item["total_return"] for item in successful)
                / len(successful)
            ),

            "equal_weight_average_cagr": (
                sum(item["cagr"] for item in successful)
                / len(successful)
            ),

            "equal_weight_average_mdd": (
                sum(item["max_drawdown"] for item in successful)
                / len(successful)
            ),

            "equal_weight_average_buy_hold_return": (
                sum(
                    item["benchmark_buy_hold_return"]
                    for item in successful
                )
                / len(successful)
            ),

            "completed_trades": sum(
                item["trade_count"]
                for item in successful
            )
        }

    else:

        summary = {
            "symbols_total": len(symbols),
            "symbols_success": 0,
            "symbols_failed": len(symbols)
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),

        "period": {
            "start": start_date.isoformat(),
            "end": end_date.isoformat()
        },

        "settings": config["backtest"],

        "summary": summary,

        "results": results,

        "limitations": config.get("notes", []) + [
            "目前股票池存在倖存者偏誤。",
            "未納入最低手續費及匯兌成本。",
            "美股監管費用使用簡化固定假設。",
            "期末未平倉部位以最後收盤價估值。",
            "勝率只計算已完成平倉交易。",
            "買進持有基準以首日開盤買入、末日收盤估值。",
            "交易訊號使用當日收盤資料，下一交易日開盤執行。"
        ]
    }

    # 輸出 JSON 報告。
    report_path = ROOT / config["outputs"]["report_json"]

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            ensure_ascii=False,
            indent=2
        )

    # 輸出逐筆交易 CSV。
    trades_path = ROOT / config["outputs"]["trades_csv"]

    pd.DataFrame(all_trades).to_csv(
        trades_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n回測完成！")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"報告位置：{report_path}")
    print(f"交易明細：{trades_path}")


if __name__ == "__main__":
    main()
