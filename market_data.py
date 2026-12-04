import os
import requests
import pandas as pd

BASE_URL = "https://sandbox.tradier.com/v1"


def get_one_minute_bars(symbol, start, end):
    token = os.getenv("TRADIER_TOKEN")

    if not token:
        raise ValueError("TRADIER_TOKEN is missing")

    response = requests.get(
        f"{BASE_URL}/markets/timesales",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json"
        },
        params={
            "symbol": symbol,
            "interval": "1min",
            "start": start,
            "end": end,
            "session_filter": "open"
        },
        timeout=30
    )

    response.raise_for_status()
    result = response.json()

    series = result.get("series")

    if not series or not series.get("data"):
        raise ValueError("No candle data returned")

    bars = series["data"]

    if isinstance(bars, dict):
        bars = [bars]

    df = pd.DataFrame(bars)

    required = ["time", "open", "high", "low", "close"]

    for column in required:
        if column not in df.columns:
            raise ValueError(f"Missing column: {column}")

    for column in ["open", "high", "low", "close"]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    df["time"] = pd.to_datetime(df["time"])
    df = df.dropna(subset=required)
    df = df.sort_values("time")
    df = df.drop_duplicates("time")

    return df.reset_index(drop=True)


if __name__ == "__main__":
    bars = get_one_minute_bars(
        "AAPL",
        "2026-12-03 09:30",
        "2026-12-03 16:00"
    )

    print(bars.tail(10).to_string(index=False))
    print(f"\nRetrieved {len(bars)} candles")

