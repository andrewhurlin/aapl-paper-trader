
import pandas as pd

from config import SYMBOL, SHARES_PER_TRADE, STARTING_BALANCE
from market_data import get_one_minute_bars
from strategy import calculate_indicators, get_signal
from risk_manager import RiskManager
from trade_logger import log_trade


def run_paper_trader(start, end, threshold):
    print("Starting PAPER simulation...")
    print(f"Symbol: {SYMBOL}")

    bars = get_one_minute_bars(SYMBOL, start, end)

    if bars.empty:
        print("No market data returned.")
        return

    bars["time"] = pd.to_datetime(bars["time"])
    bars["session"] = bars["time"].dt.date

    balance = STARTING_BALANCE
    total_trades = 0
    total_pnl = 0.0

    risk = RiskManager()

    for session, day in bars.groupby("session"):
        day = calculate_indicators(
            day.reset_index(drop=True)
        )

        risk.reset_session()
        position = None

        for i in range(len(day) - 1):
            current = day.iloc[i]
            next_bar = day.iloc[i + 1]

            elapsed = (
                next_bar["time"] - current["time"]
            ).total_seconds()

            if elapsed != 60:
                continue

            signal = get_signal(
                day.iloc[:i + 1],
                threshold
            )

            if signal is None:
                continue

            if position is not None:
                break

            if not risk.can_enter(
                current["time"].time(),
                SHARES_PER_TRADE
            ):
                continue

            position = {
                "direction": signal,
                "entry": float(next_bar["open"]),
                "shares": SHARES_PER_TRADE,
                "entry_index": i + 1
            }

            risk.record_entry()

            print(
                f"{session} | {signal} | "
                f"Entry: ${position['entry']:.2f}"
            )

            break

        if position is None:
            print(f"{session} | No valid signal")
            continue

        entry_index = position["entry_index"]
        exit_index = len(day) - 1

        # Exit at the last continuous candle if a data gap occurs.
        for j in range(entry_index + 1, len(day)):
            elapsed = (
                day.iloc[j]["time"] -
                day.iloc[j - 1]["time"]
            ).total_seconds()

            if elapsed != 60:
                exit_index = j - 1
                break

        exit_price = float(day.iloc[exit_index]["close"])
        entry_price = position["entry"]
        shares = position["shares"]

        if position["direction"] == "LONG":
            gross_pnl = (exit_price - entry_price) * shares
        else:
            gross_pnl = (entry_price - exit_price) * shares

        costs = 0.01 * shares
        net_pnl = gross_pnl - costs

        balance += net_pnl
        total_pnl += net_pnl
        total_trades += 1

        log_trade({
            "symbol": SYMBOL,
            "direction": position["direction"],
            "shares": shares,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "gross_pnl": gross_pnl,
            "costs": costs,
            "net_pnl": net_pnl,
            "status": "PAPER CLOSED"
        })

        print(
            f"Exit: ${exit_price:.2f} | "
            f"Net P&L: ${net_pnl:.2f}"
        )

    print("\nPAPER SIMULATION COMPLETE")
    print(f"Trades: {total_trades}")
    print(f"Total P&L: ${total_pnl:.2f}")
    print(f"Simulated balance: ${balance:.2f}")


if __name__ == "__main__":
    run_paper_trader(
        start="2026-12-03 09:30",
        end="2026-12-03 16:00",
        threshold=0.89533584
    )
