import argparse
import json
import time as time_mod
from datetime import datetime, time, timedelta
from pathlib import Path
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import config
from market_data import fetch_session_bars
from risk_manager import RiskManager
from strategy import evaluate_signal
from trade_logger import log_trade
from tradier_client import TradierClient

NY_TZ = ZoneInfo(config.SESSION_TIMEZONE)
STATE_FILE = config.DATA_DIR / "live_state.json"
EXIT_TRIGGER_TIME = time(15, 59, 50)  # Exit right before 16:00 ET close


def _default_state(session_str: str) -> Dict[str, Any]:
    return {
        "session_date": session_str,
        "state": "FLAT",
        "trades_today": 0,
        "order_tag": f"{config.SYMBOL}-{session_str.replace('-', '')}-LONG",
        "entry_order_id": None,
        "exit_order_id": None,
        "entry_price": None,
        "signal_time": None,
        "entry_time": None,
        "indicators": {},
    }


def load_state(session_str: str, path: Path = STATE_FILE) -> Dict[str, Any]:
    if path.exists() and path.stat().st_size > 0:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("session_date") == session_str:
            return data
    return _default_state(session_str)


def save_state(state: Dict[str, Any], path: Path = STATE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def get_available_cash(balances: Dict[str, Any]) -> float:
    cash_obj = balances.get("cash") or {}
    margin_obj = balances.get("margin") or {}
    for candidate in (
        cash_obj.get("cash_available"),
        margin_obj.get("stock_buying_power"),
        balances.get("total_cash"),
        balances.get("total_equity"),
    ):
        if candidate is not None:
            return float(candidate)
    return 0.0


def poll_order_until_terminal(
    broker: TradierClient,
    order_id: int | str,
    timeout_seconds: int = 20,
) -> Dict[str, Any]:
    """Poll single-order endpoint to confirm actual exchange fill or rejection."""
    deadline = time_mod.monotonic() + timeout_seconds
    latest: Dict[str, Any] = {}
    while time_mod.monotonic() < deadline:
        latest = broker.get_order(order_id)
        status = str(latest.get("status", "")).lower()
        if status in ("filled", "rejected", "canceled", "expired", "error"):
            return latest
        time_mod.sleep(1.0)
    return latest


def reconcile_account(
    broker: TradierClient,
    risk: RiskManager,
    state: Dict[str, Any],
) -> float:
    """Verify local state matches Tradier balances, positions, and orders."""
    balances = broker.get_balances()
    positions = broker.get_positions()
    orders = broker.get_orders(include_tags=True)

    aapl_qty = 0
    for pos in positions:
        if pos.get("symbol") == config.SYMBOL:
            aapl_qty += int(float(pos.get("quantity", 0)))

    tag = state["order_tag"]
    tagged_orders = [o for o in orders if o.get("tag") == tag]
    active_orders = [
        o for o in tagged_orders
        if str(o.get("status", "")).lower() in ("pending", "open", "partially_filled")
    ]

    # Resolve pending state if an order finished while script was offline
    if state["state"] == "PENDING_ENTRY" and state.get("entry_order_id"):
        order_info = broker.get_order(state["entry_order_id"])
        status = str(order_info.get("status", "")).lower()
        if status == "filled":
            state["state"] = "OPEN"
            state["entry_price"] = float(order_info.get("avg_fill_price") or order_info.get("price") or 0.0)
            state["trades_today"] = max(1, state["trades_today"])
            save_state(state)
        elif status in ("rejected", "canceled", "expired", "error"):
            state["state"] = "FLAT"
            save_state(state)

    if state["state"] == "PENDING_EXIT" and state.get("exit_order_id"):
        order_info = broker.get_order(state["exit_order_id"])
        status = str(order_info.get("status", "")).lower()
        if status == "filled":
            state["state"] = "FLAT"
            save_state(state)

    risk.state = state["state"]
    risk.trades_today = int(state["trades_today"])

    # Hard reconciliation checks
    if state["state"] == "FLAT" and (aapl_qty != 0 or active_orders):
        risk.halt(f"Reconciliation mismatch: local FLAT but broker qty={aapl_qty}, active_orders={len(active_orders)}")
    elif state["state"] == "OPEN" and aapl_qty != config.SHARES_PER_TRADE:
        risk.halt(f"Reconciliation mismatch: local OPEN but broker qty={aapl_qty}")

    return get_available_cash(balances)


def _sleep_until_next_bar_close() -> None:
    now = datetime.now(NY_TZ)
    next_minute = (now + timedelta(minutes=1)).replace(second=2, microsecond=0)
    wait = max(1.0, (next_minute - now).total_seconds())
    time_mod.sleep(wait)


def run_intraday_session(use_sandbox: bool = True, run_once: bool = False) -> None:
    data_client = TradierClient(use_sandbox=False)
    broker_client = TradierClient(use_sandbox=use_sandbox)
    mode_label = "sandbox" if use_sandbox else "live"

    now_ny = datetime.now(NY_TZ)
    session_str = now_ny.date().isoformat()
    state = load_state(session_str)
    risk = RiskManager()

    cash = reconcile_account(broker_client, risk, state)
    print(f"[{mode_label.upper()}] Session {session_str} | State={state['state']} | Available Cash=${cash:.2f}")

    while not risk.halted:
        clock = data_client.get_market_clock()
        if clock.get("state") != "open":
            print(f"Market state is '{clock.get('state')}'. Exiting runner.")
            break

        now_ny = datetime.now(NY_TZ)

        # 1. End-of-day exit if holding an open position
        if state["state"] == "OPEN" and now_ny.time() >= EXIT_TRIGGER_TIME:
            risk.mark_pending_exit()
            state["state"] = "PENDING_EXIT"
            save_state(state)

            exit_tag = f"{state['order_tag']}-EXIT"
            order_resp = broker_client.place_equity_order(
                symbol=config.SYMBOL,
                side="sell",
                quantity=config.SHARES_PER_TRADE,
                order_type="market",
                duration="day",
                tag=exit_tag,
            )
            exit_id = order_resp.get("id")
            state["exit_order_id"] = exit_id
            save_state(state)

            confirmed = poll_order_until_terminal(broker_client, exit_id)
            if str(confirmed.get("status", "")).lower() != "filled":
                risk.halt(f"Exit order {exit_id} did not fill: {confirmed}")
                break

            exit_price = float(confirmed.get("avg_fill_price") or confirmed.get("price") or 0.0)
            entry_price = float(state["entry_price"] or exit_price)
            gross_pnl = (exit_price - entry_price) * config.SHARES_PER_TRADE
            costs = config.ROUND_TRIP_COST_PER_SHARE * config.SHARES_PER_TRADE
            net_pnl = gross_pnl - costs

            bal_before = risk.current_balance
            risk.record_exit(net_pnl)
            state["state"] = "FLAT"
            save_state(state)

            ind = state.get("indicators", {})
            log_trade(
                {
                    "trade_id": state["order_tag"],
                    "mode": mode_label,
                    "session_date": session_str,
                    "symbol": config.SYMBOL,
                    "side": "LONG",
                    "shares": config.SHARES_PER_TRADE,
                    "signal_time": state.get("signal_time", ""),
                    "entry_time": state.get("entry_time", ""),
                    "exit_time": datetime.now(NY_TZ).isoformat(),
                    "bars_held": "",
                    "exit_reason": "EOD_CLOSE",
                    "entry_price": round(entry_price, 4),
                    "exit_price": round(exit_price, 4),
                    "gross_pnl": round(gross_pnl, 4),
                    "costs": round(costs, 4),
                    "slippage": 0.0,
                    "net_pnl": round(net_pnl, 4),
                    "balance_before": round(bal_before, 2),
                    "balance_after": round(risk.current_balance, 2),
                    "drawdown_pct": round(risk.current_drawdown_pct() * 100.0, 2),
                    "ema7": ind.get("ema7", ""),
                    "atr20": ind.get("atr20", ""),
                    "ema_dist": ind.get("ema_dist", ""),
                    "streak": ind.get("streak", ""),
                    "threshold": config.SIGNAL_THRESHOLD,
                    "order_id": f"{state.get('entry_order_id')}/{exit_id}",
                },
                log_file=config.PAPER_LOG_FILE,
            )
            print(f"Closed LONG @ ${exit_price:.2f} | Net P&L=${net_pnl:.2f}")
            break

        # 2. Evaluate completed 1-minute bars for entry
        if state["state"] == "FLAT" and now_ny.time() <= config.LAST_ENTRY_TIME:
            bars = fetch_session_bars(now_ny.date(), symbol=config.SYMBOL, client=data_client, use_cache=False)
            if len(bars) >= config.MIN_WARMUP_BARS:
                last_bar = bars.iloc[-1]
                prev_bar = bars.iloc[-2]
                bar_gap = (last_bar["time"] - prev_bar["time"]).total_seconds()
                bar_age = (now_ny - last_bar["time"]).total_seconds()

                # Ensure continuous 1-minute bar and fresh close (under 75s old)
                if bar_gap == config.EXPECTED_BAR_SECONDS and 0 <= bar_age <= 75:
                    cash = reconcile_account(broker_client, risk, state)
                    eval_res = evaluate_signal(bars)
                    if (
                        eval_res["signal"] == "LONG"
                        and not risk.halted
                        and risk.can_enter(
                            current_time=last_bar["time"],
                            shares=config.SHARES_PER_TRADE,
                            price=float(last_bar["close"]),
                            side="LONG",
                            available_balance=cash,
                        )
                    ):
                        # Duplicate-order check against broker tags
                        existing = [o for o in broker_client.get_orders(include_tags=True) if o.get("tag") == state["order_tag"]]
                        if existing:
                            risk.halt(f"Duplicate order prevented for tag {state['order_tag']}")
                            break

                        risk.mark_pending_entry()
                        state["state"] = "PENDING_ENTRY"
                        state["signal_time"] = last_bar["time"].isoformat()
                        state["indicators"] = {
                            "ema7": round(eval_res["ema7"], 6),
                            "atr20": round(eval_res["atr20"], 6),
                            "ema_dist": round(eval_res["ema_dist"], 6),
                            "streak": eval_res["streak"],
                        }
                        save_state(state)

                        order_resp = broker_client.place_equity_order(
                            symbol=config.SYMBOL,
                            side="buy",
                            quantity=config.SHARES_PER_TRADE,
                            order_type="market",
                            duration="day",
                            tag=state["order_tag"],
                        )
                        entry_id = order_resp.get("id")
                        state["entry_order_id"] = entry_id
                        save_state(state)

                        confirmed = poll_order_until_terminal(broker_client, entry_id)
                        if str(confirmed.get("status", "")).lower() == "filled":
                            fill_px = float(confirmed.get("avg_fill_price") or confirmed.get("price") or last_bar["close"])
                            risk.record_entry()
                            state["state"] = "OPEN"
                            state["trades_today"] = 1
                            state["entry_price"] = fill_px
                            state["entry_time"] = datetime.now(NY_TZ).isoformat()
                            save_state(state)
                            print(f"Entered LONG 1 {config.SYMBOL} @ ${fill_px:.2f} (order {entry_id})")
                        else:
                            risk.cancel_pending("FLAT")
                            state["state"] = "FLAT"
                            save_state(state)
                            print(f"Entry order {entry_id} not filled: {confirmed.get('status')}")

        if run_once:
            break
        _sleep_until_next_bar_close()

    if risk.halted:
        print(f"HALTED: {risk.halt_reason}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Intraday runner for AAPL LONG-only strategy.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Target live broker endpoint (blocked unless LIVE_TRADING_ENABLED=True in config.py).",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single check cycle instead of looping until market close.",
    )
    args = parser.parse_args()
    run_intraday_session(use_sandbox=not args.live, run_once=args.once)
