from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

import config


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal EMA(7), Wilder ATR(20), normalized EMA distance, and bar streak."""
    df = df.copy()
    if df.empty:
        df["ema7"] = pd.Series(dtype=float)
        df["atr20"] = pd.Series(dtype=float)
        df["ema_dist"] = pd.Series(dtype=float)
        df["streak"] = pd.Series(dtype=int)
        return df

    # Exponential Moving Average (span=7, alpha=0.25)
    df["ema7"] = df["close"].ewm(alpha=config.EMA_ALPHA, adjust=False).mean()

    # Wilder's ATR (period=20, alpha=1/20)
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr20"] = tr.ewm(alpha=config.ATR_ALPHA, adjust=False).mean()

    # Normalized distance from EMA7 in ATR units (guarded against zero ATR)
    df["ema_dist"] = np.where(
        df["atr20"] > 0,
        (df["close"] - df["ema7"]) / df["atr20"],
        np.nan,
    )

    # Consecutive directional 1-minute candles (resets on gaps or flat closes)
    closes = df["close"].to_numpy()
    elapsed = df["time"].diff().dt.total_seconds().to_numpy()
    streak = np.zeros(len(df), dtype=int)

    count = 0
    for i in range(1, len(df)):
        if elapsed[i] != config.EXPECTED_BAR_SECONDS:
            count = 0
        elif closes[i] > closes[i - 1]:
            count = count + 1 if count > 0 else 1
        elif closes[i] < closes[i - 1]:
            count = count - 1 if count < 0 else -1
        else:
            count = 0
        streak[i] = count

    df["streak"] = streak
    return df


def evaluate_signal(
    df: pd.DataFrame,
    threshold: float = config.SIGNAL_THRESHOLD,
    long_only: bool = config.LONG_ONLY,
) -> Dict[str, Any]:
    """Evaluate the latest completed bar and return signal + indicator diagnostics."""
    if len(df) < config.MIN_WARMUP_BARS:
        return {
            "signal": None,
            "ema7": np.nan,
            "atr20": np.nan,
            "ema_dist": np.nan,
            "streak": 0,
        }

    enriched = df if {"ema7", "atr20", "ema_dist", "streak"}.issubset(df.columns) else calculate_indicators(df)
    last = enriched.iloc[-1]

    ema7 = float(last["ema7"])
    atr20 = float(last["atr20"])
    ema_dist = float(last["ema_dist"])
    streak = int(last["streak"])

    signal: Optional[str] = None
    if np.isfinite(ema_dist):
        if ema_dist >= threshold and streak >= config.REQUIRED_STREAK:
            signal = "LONG"
        elif not long_only and ema_dist <= -threshold and streak <= -config.REQUIRED_STREAK:
            signal = "SHORT"

    return {
        "signal": signal,
        "ema7": ema7,
        "atr20": atr20,
        "ema_dist": ema_dist,
        "streak": streak,
    }


def get_signal(
    df: pd.DataFrame,
    threshold: float = config.SIGNAL_THRESHOLD,
    long_only: bool = config.LONG_ONLY,
) -> Optional[str]:
    """Return 'LONG', 'SHORT' (if enabled), or None based on the latest bar."""
    return evaluate_signal(df, threshold=threshold, long_only=long_only)["signal"]
