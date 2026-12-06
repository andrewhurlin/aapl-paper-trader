import argparse
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import config
from market_data import fetch_daily_bars
from strategy import DAILY_WARMUP_BARS, calculate_daily_rsi2_indicators
from trade_logger import log_trade
from tradier_client import TradierClient

NY_TZ = ZoneInfo(getattr(config, "SESSION_TIMEZONE", "America/New_York"))
SANDBOX_CAPITAL_CAP = 50000.0
ALLOCATION_PCT = 0.99
RSI_ENTRY_THRESHOLD = 35.0
CATASTROPHE_STOP_ATR = 5.0


def _extract_sandbox_cash(balances: Dict[str, Any], cap: float = SANDBOX_CAPITAL_CAP) -> float:
    """Read available cash from Tradier Sandbox balances and cap at $50,000."""
    cash_block = balances.get("cash") if isinstance(balances.get("cash"), dict) else {}
    raw_cash = (
        balances.get("total_cash")
        or cash_block.get("cash_available")
        or balances.get("total_equity")
        or cap
    )
    try:
        available = max(0.0, float(raw_cash))
    except (TypeError, ValueError):
        available = cap
    return min(available, cap)


def evaluate_sandbox_swing(
    bars: pd.DataFrame,
    held_shares: int = 0,
    avg_entry_price: float = 0.0,
    live_price: Optional[float] = None,
    deployable_cash: float = SANDBOX_CAPITAL_CAP,
) -> Dict[str, Any]:
    """Evaluate completed daily bars for a BUY, SELL, or HOLD decision."""
    if len(bars) < DAILY_WARMUP_BARS:
        return {"action": "HOLD", "reason": f"Warmup incomplete ({len(bars)}/{DAILY_WARMUP_BARS} bars)"}

    df = bars.sort_values("time").reset_index(drop=True).copy()
    df = calculate_daily_rsi2_indicators(df)
    df["sma20"] = df["close"].rolling(window=20, min_periods=20).mean()
    df["sma50"] = df["close"].rolling(window=50, min_periods=50).mean()
    df["sma100"] = df["close"].rolling(window=100, min_periods=100).mean()

    last = df.iloc[-1]
    close = float(last["close"])
    rsi2 = float(last["rsi2"])
    sma20 = float(last["sma20"])
    sma50 = float(last["sma50"])
    sma100 = float(last["sma100"])
    sma200 = float(last["sma200"])
    atr14 = float(last["atr14"])
    ref_price = float(live_price) if (live_price is not None and live_price > 0) else close

    if not (np.isfinite(sma200) and np.isfinite(sma100) and np.isfinite(atr14) and atr14 > 0):
        return {"action": "HOLD", "reason": "Indicators not ready"}

    metrics = {
        "as_of_date": str(last["date"]),
        "ref_price": round(ref_price, 2),
        "close": round(close, 2),
        "sma20": round(sma20, 2) if np.isfinite(sma20) else None,
        "sma50": round(sma50, 2) if np.isfinite(sma50) else None,
        "sma100": round(sma100, 2),
        "sma200": round(sma200, 2),
        "rsi2": round(rsi2, 2) if np.isfinite(rsi2) else None,
        "atr14": round(atr14, 2),
    }

    # 1. Manage existing Sandbox position
    if held_shares > 0:
        stop_price = (avg_entry_price - (CATASTROPHE_STOP_ATR * atr14)) if avg_entry_price > 0 else None
        if stop_price is not None and ref_price <= stop_price:
            return {"action": "SELL", "shares": held_shares, "reason": "CATASTROPHE_STOP", **metrics}
        if close < sma100:
            return {"action": "SELL", "shares": held_shares, "reason": "SMA100_TREND_EXIT", **metrics}
        return {"action": "HOLD", "shares": held_shares, "reason": "IN_UPTREND_HOLD", **metrics}

    # 2. Evaluate new entry when flat
    major_uptrend = close > sma200 and close > sma100
    trend_or_dip = (np.isfinite(sma20) and close > sma20) or (
        np.isfinite(rsi2) and rsi2 < RSI_ENTRY_THRESHOLD and np.isfinite(sma50) and close > sma50
    )
    if major_uptrend and trend_or_dip:
        target_shares = int((deployable_cash * ALLOCATION_PCT) // ref_price)
        if target_shares < 1:
            return {"action": "HOLD", "reason": "Insufficient capped cash for 1 share", **metrics}
        return {
            "action": "BUY",
            "shares": target_shares,
            "stop_price": round(ref_price - (CATASTROPHE_STOP_ATR * atr14), 2),
            "reason": "DAILY_TREND_ENTRY",
            **metrics,
        }

    return {"action": "HOLD", "reason": "NO_SIGNAL", **metrics}


def run_sandbox_cycle(
    capital_cap: float = SANDBOX_CAPITAL_CAP,
    dry_run: bool = False,
    log_file: str | Path = getattr(config, "LIVE_LOG_FILE", "data/sandbox_trades.csv"),
) -> Dict[str, Any]:
    """Run one daily swing check against Tradier Sandbox."""
    symbol = getattr(config, "SYMBOL", "AAPL")
    client = TradierClient(use_sandbox=True)

    clock = client.get_market_clock()
    market_state = str(clock.get("state", "unknown")).lower()

    balances = client.get_balances()
    deployable_cash = _extract_sandbox_cash(balances, cap=capital_cap)

    positions = client.get_positions()
    sym_pos = next((p for p in positions if str(p.get("symbol", "")).upper() == symbol.upper()), None)
    held_shares = int(float(sym_pos.get("quantity", 0))) if sym_pos else 0
    cost_basis = float(sym_pos.get("cost_basis", 0.0)) if sym_pos else 0.0
    avg_entry = (cost_basis / held_shares) if held_shares > 0 else 0.0

    open_orders = [
        o for o in client.get_orders(include_tags=True)
        if str(o.get("symbol", "")).upper() == symbol.upper()
        and str(o.get("status", "")).lower() in {"open", "pending", "partially_filled"}
    ]

    quotes = client.get_quotes(symbol)
    live_price = float(quotes[0]["last"]) if (quotes and quotes[0].get("last") is not None) else None

    now_ny = datetime.now(NY_TZ)
    today_str = now_ny.date().isoformat()
    start_str = (now_ny.date() - timedelta(days=380)).isoformat()
    daily_bars = fetch_daily_bars(
        start_date=start_str,
        end_date=today_str,
        symbol=symbol,
        client=client,
        use_cache=False,
    )
    # Only evaluate completed daily sessions if market is not yet closed
    if market_state != "closed" and not daily_bars.empty:
        daily_bars = daily_bars[daily_bars["date"] < today_str].reset_index(drop=True)

    decision = evaluate_sandbox_swing(
        bars=daily_bars,
        held_shares=held_shares,
        avg_entry_price=avg_entry,
        live_price=live_price,
        deployable_cash=deployable_cash,
    )
    decision["market_state"] = market_state
    decision["deployable_cash"] = round(deployable_cash, 2)
    decision["held_shares"] = held_shares

    if open_orders:
        decision["execution"] = f"SKIPPED_OPEN_ORDER ({len(open_orders)} pending)"
        return decision

    if decision["action"] in {"BUY", "SELL"}:
        if dry_run or market_state != "open":
            decision["execution"] = f"SKIPPED (dry_run={dry_run}, market={market_state})"
            return decision

        side = "buy" if decision["action"] == "BUY" else "sell"
        qty = int(decision["shares"])
        tag = f"swing-{side}-{now_ny.strftime('%Y%m%d')}"
        order = client.place_equity_order(
            symbol=symbol,
            side=side,
            quantity=qty,
            order_type="market",
            duration="day",
            tag=tag,
        )
        order_id = str(order.get("id", "SANDBOX"))
        decision["execution"] = f"SUBMITTED_{side.upper()} qty={qty} order_id={order_id}"

        log_trade(
            {
                "trade_id": f"{symbol}-SBX-{now_ny.strftime('%Y%m%d-%H%M%S')}",
                "mode": "sandbox_daily_trend",
                "session_date": today_str,
                "symbol": symbol,
                "side": "LONG" if side == "buy" else "SELL",
                "shares": qty,
                "signal_time": now_ny.isoformat(),
                "entry_time": now_ny.isoformat(),
                "exit_time": now_ny.isoformat(),
                "bars_held": 0,
                "exit_reason": decision["reason"],
                "entry_price": decision["ref_price"],
                "exit_price": decision["ref_price"],
                "gross_pnl": 0.0,
                "costs": 0.0,
                "slippage": 0.0,
                "net_pnl": 0.0,
                "balance_before": round(deployable_cash, 2),
                "balance_after": round(deployable_cash, 2),
                "drawdown_pct": 0.0,
                "ema7": decision.get("sma100", 0.0),
                "atr20": decision.get("atr14", 0.0),
                "ema_dist": decision.get("rsi2", 50.0),
                "streak": 1,
                "threshold": RSI_ENTRY_THRESHOLD,
                "order_id": order_id,
            },
            log_file=log_file,
        )
    else:
        decision["execution"] = "NO_ORDER_NEEDED"

    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run daily swing check on Tradier Sandbox ($50k cap).")
    parser.add_argument("--capital", type=float, default=SANDBOX_CAPITAL_CAP, help="Max Sandbox capital ($)")
    parser.add_argument("--dry-run", action="store_true", help="Evaluate signal without placing an order")
    args = parser.parse_args()

    result = run_sandbox_cycle(capital_cap=args.capital, dry_run=args.dry_run)
    print("=== Tradier Sandbox Daily Swing Runner ($50,000 Cap) ===")
    for k, v in result.items():
        print(f"{k:18s}: {v}")
