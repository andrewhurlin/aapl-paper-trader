import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import config
from market_data import fetch_multi_session_bars
from risk_manager import RiskManager
from strategy import (
    PULLBACK_WARMUP_BARS,
    calculate_5m_pullback_indicators,
    calculate_indicators,
    evaluate_5m_pullback_signal,
    evaluate_signal,
    resample_to_5min,
)
from trade_logger import (
    calculate_performance_stats,
    format_performance_report,
    log_trade,
    reset_log,
)
from tradier_client import TradierClient

NY_TZ = ZoneInfo(config.SESSION_TIMEZONE)
FIVE_MIN_SECONDS = 300


def run_backtest(
    bars: pd.DataFrame,
    starting_balance: float = config.STARTING_BALANCE,
    shares: int = config.SHARES_PER_TRADE,
    threshold: float = config.SIGNAL_THRESHOLD,
    slippage_per_share: float = config.DEFAULT_SLIPPAGE_PER_SHARE,
    use_vwap_filter: bool = True,
    atr_stop_mult: float = 1.5,
    use_ema_exit: bool = True,
    log_file: str | Path = config.BACKTEST_LOG_FILE,
) -> Dict[str, Any]:
    """Run the 1-minute historical backtest (kept for unit-test compatibility)."""
    reset_log(log_file)
    risk = RiskManager(starting_balance=starting_balance)

    if bars.empty:
        return calculate_performance_stats(
            log_file=log_file,
            starting_balance=starting_balance,
            total_sessions=0,
        )

    df = bars.copy()
    if "session" not in df.columns:
        df["session"] = df["time"].dt.strftime("%Y-%m-%d")

    sessions = sorted(df["session"].unique())

    for session_str in sessions:
        risk.reset_session()
        day = (
            df[df["session"] == session_str]
            .sort_values("time")
            .reset_index(drop=True)
        )
        if len(day) < max(3, config.MIN_WARMUP_BARS + 1):
            continue

        day = calculate_indicators(day)
        elapsed_prev = day["time"].diff().dt.total_seconds()

        position: Optional[Dict[str, Any]] = None
        entry_idx: Optional[int] = None

        for i in range(config.MIN_WARMUP_BARS - 1, len(day) - 1):
            if elapsed_prev.iloc[i] != config.EXPECTED_BAR_SECONDS:
                continue
            if elapsed_prev.iloc[i + 1] != config.EXPECTED_BAR_SECONDS:
                continue

            current_bar = day.iloc[i]
            next_bar = day.iloc[i + 1]

            if not risk.can_enter(
                current_time=current_bar["time"],
                shares=shares,
                price=float(next_bar["open"]),
                side="LONG",
                available_balance=risk.current_balance,
            ):
                continue

            eval_res = evaluate_signal(
                day.iloc[: i + 1],
                threshold=threshold,
                use_vwap_filter=use_vwap_filter,
            )
            signal = eval_res["signal"]
            if signal is None:
                continue

            raw_open = float(next_bar["open"])
            fill_entry = raw_open + slippage_per_share
            entry_atr = float(eval_res["atr20"])
            stop_price = (
                round(fill_entry - (atr_stop_mult * entry_atr), 4)
                if atr_stop_mult > 0 and np.isfinite(entry_atr) and entry_atr > 0
                else None
            )

            risk.mark_pending_entry()
            risk.record_entry()
            entry_idx = i + 1
            position = {
                "side": signal,
                "shares": shares,
                "signal_time": current_bar["time"],
                "entry_time": next_bar["time"],
                "entry_price": round(fill_entry, 4),
                "stop_price": stop_price,
                "ema7": round(eval_res["ema7"], 6),
                "atr20": round(entry_atr, 6),
                "ema_dist": round(eval_res["ema_dist"], 6),
                "streak": eval_res["streak"],
            }
            break

        if position is None or entry_idx is None:
            continue

        exit_idx = entry_idx
        exit_reason = "EOD_CLOSE"
        raw_exit = float(day.iloc[entry_idx]["close"])
        stop_price = position["stop_price"]

        for j in range(entry_idx, len(day)):
            if j > entry_idx and elapsed_prev.iloc[j] != config.EXPECTED_BAR_SECONDS:
                exit_idx = j - 1
                exit_reason = "DATA_GAP_EXIT"
                raw_exit = float(day.iloc[exit_idx]["close"])
                break

            bar_j = day.iloc[j]
            bar_open = float(bar_j["open"])
            bar_low = float(bar_j["low"])
            bar_close = float(bar_j["close"])
            bar_ema7 = float(bar_j["ema7"])

            if stop_price is not None and bar_low <= stop_price:
                exit_idx = j
                exit_reason = "ATR_STOP"
                raw_exit = min(bar_open, stop_price)
                break

            if use_ema_exit and np.isfinite(bar_ema7) and bar_close < bar_ema7:
                exit_idx = j
                exit_reason = "EMA7_EXIT"
                raw_exit = bar_close
                break

            exit_idx = j
            raw_exit = bar_close

        exit_bar = day.iloc[exit_idx]
        fill_exit = raw_exit - slippage_per_share
        gross_pnl = (fill_exit - position["entry_price"]) * shares
        costs = config.ROUND_TRIP_COST_PER_SHARE * shares
        total_slippage = (slippage_per_share * 2.0) * shares
        net_pnl = gross_pnl - costs

        balance_before = risk.current_balance
        risk.mark_pending_exit()
        risk.record_exit(net_pnl)

        log_trade(
            {
                "trade_id": f"{config.SYMBOL}-{session_str.replace('-', '')}-01",
                "mode": "backtest_1m",
                "session_date": session_str,
                "symbol": config.SYMBOL,
                "side": position["side"],
                "shares": shares,
                "signal_time": position["signal_time"].isoformat(),
                "entry_time": position["entry_time"].isoformat(),
                "exit_time": exit_bar["time"].isoformat(),
                "bars_held": (exit_idx - entry_idx) + 1,
                "exit_reason": exit_reason,
                "entry_price": position["entry_price"],
                "exit_price": round(fill_exit, 4),
                "gross_pnl": round(gross_pnl, 4),
                "costs": round(costs, 4),
                "slippage": round(total_slippage, 4),
                "net_pnl": round(net_pnl, 4),
                "balance_before": round(balance_before, 2),
                "balance_after": round(risk.current_balance, 2),
                "drawdown_pct": round(risk.current_drawdown_pct() * 100.0, 2),
                "ema7": position["ema7"],
                "atr20": position["atr20"],
                "ema_dist": position["ema_dist"],
                "streak": position["streak"],
                "threshold": threshold,
                "order_id": "SIM",
            },
            log_file=log_file,
        )

    return calculate_performance_stats(
        log_file=log_file,
        starting_balance=starting_balance,
        total_sessions=len(sessions),
    )


def run_5m_pullback_backtest(
    bars: pd.DataFrame,
    starting_balance: float = config.STARTING_BALANCE,
    shares: int = config.SHARES_PER_TRADE,
    slippage_per_share: float = config.DEFAULT_SLIPPAGE_PER_SHARE,
    initial_stop_atr: float = 1.5,
    trail_stop_atr: float = 2.0,
    log_file: str | Path = config.BACKTEST_LOG_FILE,
) -> Dict[str, Any]:
    """Run causal 5-minute VWAP/EMA(20) pullback backtest with ATR trailing stop."""
    reset_log(log_file)
    risk = RiskManager(starting_balance=starting_balance)

    if bars.empty:
        return calculate_performance_stats(
            log_file=log_file,
            starting_balance=starting_balance,
            total_sessions=0,
        )

    df_1m = bars.copy()
    if "session" not in df_1m.columns:
        df_1m["session"] = df_1m["time"].dt.strftime("%Y-%m-%d")

    sessions = sorted(df_1m["session"].unique())
    df_5m = resample_to_5min(df_1m)
    if df_5m.empty:
        return calculate_performance_stats(
            log_file=log_file,
            starting_balance=starting_balance,
            total_sessions=len(sessions),
        )

    df_5m["session"] = df_5m["time"].dt.strftime("%Y-%m-%d")

    for session_str in sessions:
        risk.reset_session()
        day = (
            df_5m[df_5m["session"] == session_str]
            .sort_values("time")
            .reset_index(drop=True)
        )
        if len(day) < PULLBACK_WARMUP_BARS + 1:
            continue

        day = calculate_5m_pullback_indicators(day)
        elapsed_prev = day["time"].diff().dt.total_seconds()

        position: Optional[Dict[str, Any]] = None
        entry_idx: Optional[int] = None

        for i in range(PULLBACK_WARMUP_BARS - 1, len(day) - 1):
            if elapsed_prev.iloc[i] != FIVE_MIN_SECONDS:
                continue
            if elapsed_prev.iloc[i + 1] != FIVE_MIN_SECONDS:
                continue

            current_bar = day.iloc[i]
            next_bar = day.iloc[i + 1]

            if not risk.can_enter(
                current_time=current_bar["time"],
                shares=shares,
                price=float(next_bar["open"]),
                side="LONG",
                available_balance=risk.current_balance,
            ):
                continue

            eval_res = evaluate_5m_pullback_signal(day.iloc[: i + 1])
            if eval_res["signal"] != "LONG":
                continue

            fill_entry = float(next_bar["open"]) + slippage_per_share
            entry_atr = float(eval_res["atr14"])
            init_stop = round(fill_entry - (initial_stop_atr * entry_atr), 4)

            risk.mark_pending_entry()
            risk.record_entry()
            entry_idx = i + 1
            position = {
                "side": "LONG",
                "shares": shares,
                "signal_time": current_bar["time"],
                "entry_time": next_bar["time"],
                "entry_price": round(fill_entry, 4),
                "initial_stop": init_stop,
                "active_stop": init_stop,
                "peak_price": fill_entry,
                "ema20": round(eval_res["ema20"], 6),
                "atr14": round(entry_atr, 6),
                "vwap": round(eval_res["vwap"], 6),
            }
            break

        if position is None or entry_idx is None:
            continue

        exit_idx = entry_idx
        exit_reason = "EOD_CLOSE"
        raw_exit = float(day.iloc[entry_idx]["close"])

        for j in range(entry_idx, len(day)):
            if j > entry_idx and elapsed_prev.iloc[j] != FIVE_MIN_SECONDS:
                exit_idx = j - 1
                exit_reason = "DATA_GAP_EXIT"
                raw_exit = float(day.iloc[exit_idx]["close"])
                break

            bar_j = day.iloc[j]
            bar_open = float(bar_j["open"])
            bar_high = float(bar_j["high"])
            bar_low = float(bar_j["low"])
            bar_close = float(bar_j["close"])
            bar_vwap = float(bar_j["vwap"])
            bar_atr = float(bar_j["atr14"])

            # 1. Check stop-loss / trailing stop against bar low before advancing trail
            active_stop = position["active_stop"]
            if bar_low <= active_stop:
                exit_idx = j
                exit_reason = "TRAIL_STOP" if active_stop > position["initial_stop"] else "ATR_STOP"
                raw_exit = min(bar_open, active_stop)
                break

            # 2. Advance trailing stop using completed bar high (causal for bar j+1)
            if bar_high > position["peak_price"]:
                position["peak_price"] = bar_high
                trailed = round(bar_high - (trail_stop_atr * position["atr14"]), 4)
                if trailed > position["active_stop"]:
                    position["active_stop"] = trailed

            # 3. Exit if intraday uptrend breaks decisively below VWAP
            if np.isfinite(bar_vwap) and np.isfinite(bar_atr) and bar_close < (bar_vwap - 0.15 * bar_atr):
                exit_idx = j
                exit_reason = "VWAP_EXIT"
                raw_exit = bar_close
                break

            exit_idx = j
            raw_exit = bar_close

        exit_bar = day.iloc[exit_idx]
        fill_exit = raw_exit - slippage_per_share
        gross_pnl = (fill_exit - position["entry_price"]) * shares
        costs = config.ROUND_TRIP_COST_PER_SHARE * shares
        total_slippage = (slippage_per_share * 2.0) * shares
        net_pnl = gross_pnl - costs

        balance_before = risk.current_balance
        risk.mark_pending_exit()
        risk.record_exit(net_pnl)

        log_trade(
            {
                "trade_id": f"{config.SYMBOL}-{session_str.replace('-', '')}-5M",
                "mode": "backtest_5m_pullback",
                "session_date": session_str,
                "symbol": config.SYMBOL,
                "side": "LONG",
                "shares": shares,
                "signal_time": position["signal_time"].isoformat(),
                "entry_time": position["entry_time"].isoformat(),
                "exit_time": exit_bar["time"].isoformat(),
                "bars_held": (exit_idx - entry_idx) + 1,
                "exit_reason": exit_reason,
                "entry_price": position["entry_price"],
                "exit_price": round(fill_exit, 4),
                "gross_pnl": round(gross_pnl, 4),
                "costs": round(costs, 4),
                "slippage": round(total_slippage, 4),
                "net_pnl": round(net_pnl, 4),
                "balance_before": round(balance_before, 2),
                "balance_after": round(risk.current_balance, 2),
                "drawdown_pct": round(risk.current_drawdown_pct() * 100.0, 2),
                "ema7": position["ema20"],
                "atr20": position["atr14"],
                "ema_dist": round((position["entry_price"] - position["vwap"]) / position["atr14"], 6),
                "streak": 1,
                "threshold": trail_stop_atr,
                "order_id": "SIM",
            },
            log_file=log_file,
        )

    return calculate_performance_stats(
        log_file=log_file,
        starting_balance=starting_balance,
        total_sessions=len(sessions),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run multi-session AAPL strategy backtest.")
    default_end = datetime.now(NY_TZ).date() - timedelta(days=1)
    default_start = default_end - timedelta(days=28)

    parser.add_argument("--start", default=default_start.isoformat(), help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=default_end.isoformat(), help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--mode",
        choices=["5m", "1m"],
        default="5m",
        help="Strategy mode: 5m VWAP/EMA20 pullback (default) or 1m momentum",
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=config.DEFAULT_SLIPPAGE_PER_SHARE,
        help="Slippage per share per side ($)",
    )
    args = parser.parse_args()

    client = TradierClient()
    historical_bars = fetch_multi_session_bars(
        start_date=args.start,
        end_date=args.end,
        symbol=config.SYMBOL,
        client=client,
        use_cache=True,
    )
    if args.mode == "5m":
        summary = run_5m_pullback_backtest(
            bars=historical_bars,
            slippage_per_share=args.slippage,
        )
    else:
        summary = run_backtest(
            bars=historical_bars,
            slippage_per_share=args.slippage,
        )
    print(format_performance_report(summary))
