
import pandas as pd
import numpy as np

def calculate_indicators(df):
    df = df.copy()

    df["ema7"] = df["close"].ewm(
        alpha=0.25, adjust=False
    ).mean()

    previous_close = df["close"].shift(1)

    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - previous_close).abs(),
        (df["low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    tr.iloc[0] = df["high"].iloc[0] - df["low"].iloc[0]

    df["atr20"] = tr.ewm(
        alpha=1/20, adjust=False
    ).mean()

    df["ema_dist"] = (
        (df["close"] - df["ema7"]) / df["atr20"]
    )

    streak = []
    count = 0

    for i in range(len(df)):
        if i == 0:
            count = 0
        else:
            elapsed = (
                df["time"].iloc[i] -
                df["time"].iloc[i-1]
            ).total_seconds()

            change = (
                df["close"].iloc[i] -
                df["close"].iloc[i-1]
            )

            if elapsed != 60:
                count = 0
            elif change > 0:
                count = max(0, count) + 1
            elif change < 0:
                count = min(0, count) - 1
            else:
                count = 0

        streak.append(count)

    df["streak"] = streak

    return df


def get_signal(df, threshold):
    if len(df) < 2:
        return None

    last = df.iloc[-1]

    if (
        last["ema_dist"] >= threshold
        and last["streak"] >= 2
    ):
        return "LONG"

    if (
        last["ema_dist"] <= -threshold
        and last["streak"] <= -2
    ):
        return "SHORT"

    return None
