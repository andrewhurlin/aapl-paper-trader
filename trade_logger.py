
import csv
import os
from datetime import datetime, timezone

LOG_FILE = "paper_trades.csv"

FIELDS = [
    "timestamp",
    "symbol",
    "direction",
    "shares",
    "entry_price",
    "exit_price",
    "gross_pnl",
    "costs",
    "net_pnl",
    "status"
]


def log_trade(trade):
    file_exists = os.path.exists(LOG_FILE)

    with open(LOG_FILE, "a", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        if not file_exists:
            writer.writeheader()

        row = {field: trade.get(field, "") for field in FIELDS}
        row["timestamp"] = datetime.now(
            timezone.utc
        ).isoformat()

        writer.writerow(row)


def get_total_pnl():
    if not os.path.exists(LOG_FILE):
        return 0.0

    total = 0.0

    with open(LOG_FILE, "r", newline="") as file:
        reader = csv.DictReader(file)

        for row in reader:
            try:
                total += float(row["net_pnl"])
            except (ValueError, TypeError):
                continue

    return total


if __name__ == "__main__":
    print("Paper trade logger ready.")
    print(f"Recorded P&L: ${get_total_pnl():.2f}")
