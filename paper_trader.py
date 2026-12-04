import pandas as pd

from config import (
    SYMBOL,
    SHARES_PER_TRADE,
    STARTING_BALANCE
)
from market_data import get_one_minute_bars
from strategy import calculate_indicators, get_signal
from risk_manager import RiskManager
from trade_logger import log_trade, get_total_pnl


def run_paper_trader(start, end, threshold):
    print("Starting paper trader...")
    print(f"Symbol: {SYMBOL}")

    bars = get_one_minute_bars(SYMBOL, start, end)

    if bars.empty:
        print("No market data returned.")
        return

    bars["time"] = pd.to_datetime(bars["time"])

    # Calculate indicators independently for each session.
    bars["session"] = bars["time"].dt.date

    balance = STARTING_BALANCE
    risk = RiskManager()
    trades = 0

    for session, day in bars.groupby("session"):
        day = calculate_indicators(
            day.reset_index(drop=True)
        )

        risk.reset_session()
        position = None

        for i in range(len(day) - 1):
            current = day.iloc[i]
            next_bar = day.iloc[i + 1]

            # Only enter when the next bar is exactly one minute later.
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

            current_time = current["time"].time()

            if not risk.can_enter(
                current_time,
                SHARES_PER_TRADE
            ):
                continue

            entry_price = float(next_bar["open"])
            exit_price = float(day.iloc[-1]["close"])

            if signal == "LONG":
                gross_pnl = (
                    exit_price - entry_price
                ) * SHARES_PER_TRADE
            else:
                gross_pnl = (
                    entry_price - exit_price
                ) * SHARES_PER_TRADE

            costs = 0.01 * SHARES_PER_TRADE
            net_pnl = gross_pnl - costs

            balance += net_pnl
            trades += 1
            risk.record_entry()

            log_trade({
                "symbol": SYMBOL,
                "direction": signal,
                "shares": SHARES_PER_TRADE,
                "entry_price": entry_price,
                "exit_price": exit_price,
                "gross_pnl": gross_pnl,
                "costs": costs,
                "net_pnl": net_pnl,
                "status": "CLOSED"
            })

            print(
                f"{session} | {signal} | "
                f"Entry ${entry_price:.2f} | "
                f"Exit ${exit_price:.2f} | "
                f"Net ${net_pnl:.2f}"
            )

            # One trade per session.
            break

    print("\nPaper trading finished.")
    print(f"Trades: {trades}")
    print(f"Total recorded P&L: ${get_total_pnl():.2f}")
    print(f"Simulated balance: ${balance:.2f}")


if __name__ == "__main__":
    run_paper_trader(
        start="2026-12-03 09:30",
        end="2026-12-03 16:00",
        threshold=0.89533584 # Temporary placeholder; not the calibrated q85.
  )
