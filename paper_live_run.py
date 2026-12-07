"""One-run AAPL market-data paper simulation.

Uses public Yahoo Finance data. Never connects to a broker or places orders.
"""

from datetime import date, datetime, timezone
import json
import traceback

from market_data import YahooMarketData
from options_paper import OptionsPaperAccount
from paper_runner import run_paper_signal


def main():
    started = datetime.now(timezone.utc)

    print("=" * 55)
    print("AAPL PAPER SIMULATOR")
    print("Mode: PAPER ONLY — NO REAL ORDERS")
    print("=" * 55)
    print(f"Started (UTC): {started.isoformat()}")

    market = YahooMarketData("AAPL")

    print("\nFetching daily AAPL prices...")
    daily_prices = market.get_daily_prices()
    print(f"Daily bars received: {len(daily_prices)}")
    print(f"Latest daily bar: {daily_prices.index[-1]}")

    print("\nFetching AAPL option quotes...")
    option_chain = market.get_option_chain(today=date.today())
    print(f"Usable option quotes received: {len(option_chain)}")

    calls = sum(q.right == "call" for q in option_chain)
    puts = sum(q.right == "put" for q in option_chain)

    print(f"Calls: {calls}")
    print(f"Puts: {puts}")

    account = OptionsPaperAccount(starting_cash=1000.0)

    print("\nEvaluating paper signal...")
    result = run_paper_signal(
        daily_prices=daily_prices,
        option_chain=option_chain,
        account=account,
        today=date.today(),
    )

    print("\nSIMULATION RESULT")
    print(json.dumps(result, indent=2, default=str))

    print("\nACCOUNT SUMMARY")
    print(f"Simulated cash: ${account.cash:.2f}")
    print(f"Open positions: {len(account.positions)}")
    print(f"Realized P&L: ${account.realized_pnl:.2f}")
    print(f"Unrealized P&L: ${account.unrealized_pnl():.2f}")
    print(
        "Estimated account value: "
        f"${account.cash + account.unrealized_pnl():.2f}"
    )

    print("\nData source: Yahoo Finance")
    print("Quotes may be delayed. This is not a live execution system.")
    print("No real money was used.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nSIMULATION ERROR: {exc}")
        traceback.print_exc()
        raise
