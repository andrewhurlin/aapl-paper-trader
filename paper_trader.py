import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import config
from market_data import fetch_daily_bars, fetch_multi_session_bars
from risk_manager import RiskManager
from strategy import (
    DAILY_WARMUP_BARS,
    calculate_daily_rsi2_indicators,
    calculate_indicators,
    evaluate_daily_rsi2_signal,
    evaluate_signal,
)
from trade_logger import (
    calculate_performance_stats,
    format_performance_report,
    log_trade,
    reset_log,
)
from tradier_client import TradierClient

NY_TZ = ZoneInfo(config.SESSION_TIMEZONE)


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


def run_daily_rsi2_backtest(
    bars: pd.DataFrame,
    starting_balance: float = config.STARTING_BALANCE,
    shares: int = config.SHARES_PER_TRADE,
    rsi_entry_threshold: float = 10.0,
    atr_stop_mult: float = 3.0,
    max_hold_days: int = 10,
    slippage_per_share: float = config.DEFAULT_SLIPPAGE_PER_SHARE,
    log_file: str | Path = config.BACKTEST_LOG_FILE,
) -> Dict[str, Any]:
    """Run causal multi-year daily RSI(2) uptrend pullback swing backtest."""
    reset_log(log_file)
    risk = RiskManager(starting_balance=starting_balance)

    if bars.empty:
        return calculate_performance_stats(
            log_file=log_file,
            starting_balance=starting_balance,
            total_sessions=0,
        )

    df = bars.sort_values("time").reset_index(drop=True).copy()
    if "date" not in df.columns:
        df["date"] = df["time"].dt.strftime("%Y-%m-%d")

    df = calculate_daily_rsi2_indicators(df)
    active_sessions = max(0, len(df) - DAILY_WARMUP_BARS)

    position: Optional[Dict[str, Any]] = None
    entry_idx: Optional[int] = None
    trade_num = 0

    for i in range(DAILY_WARMUP_BARS - 1, len(df) - 1):
        # 1. Manage open swing position on day i
        if position is not None and entry_idx is not None:
            bar_i = df.iloc[i]
            bar_open = float(bar_i["open"])
            bar_low = float(bar_i["low"])
            bar_close = float(bar_i["close"])
            bar_sma5 = float(bar_i["sma5"])
            days_held = (i - entry_idx) + 1

            exit_reason: Optional[str] = None
            raw_exit = bar_close

            if position["stop_price"] is not None and bar_low <= position["stop_price"]:
                exit_reason = "ATR_STOP"
                raw_exit = min(bar_open, position["stop_price"])
            elif np.isfinite(bar_sma5) and bar_close > bar_sma5:
                exit_reason = "SMA5_EXIT"
                raw_exit = bar_close
            elif days_held >= max_hold_days:
                exit_reason = "TIME_STOP"
                raw_exit = bar_close

            if exit_reason is not None:
                fill_exit = raw_exit - slippage_per_share
                gross_pnl = (fill_exit - position["entry_price"]) * shares
                costs = config.ROUND_TRIP_COST_PER_SHARE * shares
                total_slippage = (slippage_per_share * 2.0) * shares
                net_pnl = gross_pnl - costs

                balance_before = risk.current_balance
                risk.mark_pending_exit()
                risk.record_exit(net_pnl)
                trade_num += 1

                log_trade(
                    {
                        "trade_id": f"{config.SYMBOL}-DAILY-{trade_num:03d}",
                        "mode": "backtest_daily_rsi2",
                        "session_date": str(bar_i["date"]),
                        "symbol": config.SYMBOL,
                        "side": "LONG",
                        "shares": shares,
                        "signal_time": position["signal_time"].isoformat(),
                        "entry_time": position["entry_time"].isoformat(),
                        "exit_time": bar_i["time"].isoformat(),
                        "bars_held": days_held,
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
                        "ema7": position["sma5"],
                        "atr20": position["atr14"],
                        "ema_dist": position["rsi2"],
                        "streak": 1,
                        "threshold": rsi_entry_threshold,
                        "order_id": "SIM",
                    },
                    log_file=log_file,
                )
                position = None
                entry_idx = None
                continue

        # 2. Evaluate new swing entry at day i close -> enter at day i+1 open
        if position is None:
            eval_res = evaluate_daily_rsi2_signal(
                df.iloc[: i + 1],
                rsi_entry_threshold=rsi_entry_threshold,
            )
            if eval_res["signal"] == "LONG":
                next_bar = df.iloc[i + 1]
                raw_open = float(next_bar["open"])
                fill_entry = raw_open + slippage_per_share

                risk.reset_session()
                entry_check_time = next_bar["time"].replace(hour=9, minute=35)
                if not risk.can_enter(
                    current_time=entry_check_time,
                    shares=shares,
                    price=fill_entry,
                    side="LONG",
                    available_balance=risk.current_balance,
                ):
                    continue

                entry_atr = float(eval_res["atr14"])
                stop_price = (
                    round(fill_entry - (atr_stop_mult * entry_atr), 4)
                    if atr_stop_mult > 0 and np.isfinite(entry_atr) and entry_atr > 0
                    else None
                )

                risk.mark_pending_entry()
                risk.record_entry()
                entry_idx = i + 1
                position = {
                    "signal_time": df.iloc[i]["time"],
                    "entry_time": next_bar["time"],
                    "entry_price": round(fill_entry, 4),
                    "stop_price": stop_price,
                    "sma5": round(eval_res["sma5"], 6),
                    "atr14": round(entry_atr, 6),
                    "rsi2": round(eval_res["rsi2"], 6),
                }

    # Close any open position on the final available daily bar
    if position is not None and entry_idx is not None:
        last_idx = len(df) - 1
        last_bar = df.iloc[last_idx]
        fill_exit = float(last_bar["close"]) - slippage_per_share
        gross_pnl = (fill_exit - position["entry_price"]) * shares
        costs = config.ROUND_TRIP_COST_PER_SHARE * shares
        total_slippage = (slippage_per_share * 2.0) * shares
        net_pnl = gross_pnl - costs

        balance_before = risk.current_balance
        risk.mark_pending_exit()
        risk.record_exit(net_pnl)
        trade_num += 1

        log_trade(
            {
                "trade_id": f"{config.SYMBOL}-DAILY-{trade_num:03d}",
                "mode": "backtest_daily_rsi2",
                "session_date": str(last_bar["date"]),
                "symbol": config.SYMBOL,
                "side": "LONG",
                "shares": shares,
                "signal_time": position["signal_time"].isoformat(),
                "entry_time": position["entry_time"].isoformat(),
                "exit_time": last_bar["time"].isoformat(),
                "bars_held": (last_idx - entry_idx) + 1,
                "exit_reason": "END_OF_DATA",
                "entry_price": position["entry_price"],
                "exit_price": round(fill_exit, 4),
                "gross_pnl": round(gross_pnl, 4),
                "costs": round(costs, 4),
                "slippage": round(total_slippage, 4),
                "net_pnl": round(net_pnl, 4),
                "balance_before": round(balance_before, 2),
                "balance_after": round(risk.current_balance, 2),
                "drawdown_pct": round(risk.current_drawdown_pct() * 100.0, 2),
                "ema7": position["sma5"],
                "atr20": position["atr14"],
                "ema_dist": position["rsi2"],
                "streak": 1,
                "threshold": rsi_entry_threshold,
                "order_id": "SIM",
            },
            log_file=log_file,
        )

    return calculate_performance_stats(
        log_file=log_file,
        starting_balance=starting_balance,
        total_sessions=active_sessions,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run multi-session AAPL strategy backtest.")
    default_end = datetime.now(NY_TZ).date() - timedelta(days=1)
    default_start = default_end - timedelta(days=730)

    parser.add_argument("--start", default=default_start.isoformat(), help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=default_end.isoformat(), help="End date (YYYY-MM-DD)")
    parser.add_argument(
        "--mode",
        choices=["daily", "1m"],
        default="daily",
        help="Backtest mode: daily RSI(2) swing (default) or 1m intraday",
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=config.DEFAULT_SLIPPAGE_PER_SHARE,
        help="Slippage per share per side ($)",
    )
    args = parser.parse_args()

    client = TradierClient()
    if args.mode == "daily":
        daily_bars = fetch_daily_bars(
            start_date=args.start,
            end_date=args.end,
            symbol=config.SYMBOL,
            client=client,
            use_cache=True,
        )
        summary = run_daily_rsi2_backtest(
            bars=daily_bars,
            slippage_per_share=args.slippage,
        )
    else:
        historical_bars = fetch_multi_session_bars(
            start_date=args.start,
            end_date=args.end,
            symbol=config.SYMBOL,
            client=client,
            use_cache=True,
        )
        summary = run_backtest(
            bars=historical_bars,
            slippage_per_share=args.slippage,
        )
    print(format_performance_report(summary))
