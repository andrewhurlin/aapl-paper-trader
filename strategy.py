from datetime import time
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

import config

PULLBACK_WARMUP_BARS = 12  # 12 x 5-min bars = 60 min (waits until ~10:30 ET)
PULLBACK_LAST_ENTRY = time(15, 15)


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal EMA(7), Wilder ATR(20), session VWAP, EMA distance, and bar streak."""
    df = df.copy()
    if df.empty:
        df["ema7"] = pd.Series(dtype=float)
        df["atr20"] = pd.Series(dtype=float)
        df["vwap"] = pd.Series(dtype=float)
        df["ema_dist"] = pd.Series(dtype=float)
        df["streak"] = pd.Series(dtype=int)
        return df

    df["ema7"] = df["close"].ewm(alpha=config.EMA_ALPHA, adjust=False).mean()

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

    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = pd.to_numeric(df.get("volume", 0.0), errors="coerce").fillna(0.0)
    session_dates = df["time"].dt.date

    pv = typical_price * vol
    cum_pv = pv.groupby(session_dates).cumsum()
    cum_vol = vol.groupby(session_dates).cumsum()
    fallback_vwap = typical_price.groupby(session_dates).expanding().mean().reset_index(level=0, drop=True)
    df["vwap"] = np.where(cum_vol > 0, cum_pv / cum_vol, fallback_vwap)

    df["ema_dist"] = np.where(
        df["atr20"] > 0,
        (df["close"] - df["ema7"]) / df["atr20"],
        np.nan,
    )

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
    use_vwap_filter: bool = True,
) -> Dict[str, Any]:
    """Evaluate the latest completed 1-minute bar."""
    if len(df) < config.MIN_WARMUP_BARS:
        return {
            "signal": None,
            "ema7": np.nan,
            "atr20": np.nan,
            "vwap": np.nan,
            "ema_dist": np.nan,
            "streak": 0,
        }

    required_cols = {"ema7", "atr20", "vwap", "ema_dist", "streak"}
    enriched = df if required_cols.issubset(df.columns) else calculate_indicators(df)
    last = enriched.iloc[-1]

    close = float(last["close"])
    ema7 = float(last["ema7"])
    atr20 = float(last["atr20"])
    vwap = float(last["vwap"])
    ema_dist = float(last["ema_dist"])
    streak = int(last["streak"])

    signal: Optional[str] = None
    if np.isfinite(ema_dist):
        above_vwap = (not use_vwap_filter) or (np.isfinite(vwap) and close > vwap)
        below_vwap = (not use_vwap_filter) or (np.isfinite(vwap) and close < vwap)

        if above_vwap and ema_dist >= threshold and streak >= config.REQUIRED_STREAK:
            signal = "LONG"
        elif not long_only and below_vwap and ema_dist <= -threshold and streak <= -config.REQUIRED_STREAK:
            signal = "SHORT"

    return {
        "signal": signal,
        "ema7": ema7,
        "atr20": atr20,
        "vwap": vwap,
        "ema_dist": ema_dist,
        "streak": streak,
    }


def get_signal(
    df: pd.DataFrame,
    threshold: float = config.SIGNAL_THRESHOLD,
    long_only: bool = config.LONG_ONLY,
    use_vwap_filter: bool = True,
) -> Optional[str]:
    """Return 'LONG', 'SHORT' (if enabled), or None based on the latest 1m bar."""
    return evaluate_signal(
        df,
        threshold=threshold,
        long_only=long_only,
        use_vwap_filter=use_vwap_filter,
    )["signal"]


def resample_to_5min(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate regular-session 1-minute bars into complete causal 5-minute OHLCV bars."""
    cols = ["time", "open", "high", "low", "close", "volume"]
    if df.empty:
        return pd.DataFrame(columns=cols)

    work = df.sort_values("time").copy()
    work["session_date"] = work["time"].dt.date
    frames = []

    for _, group in work.groupby("session_date", sort=True):
        g = group.set_index("time")
        agg = g.resample("5min", label="left", closed="left").agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            bar_count=("close", "count"),
        )
        # Keep only complete 5-minute bars so partial candles never distort signals
        agg = agg[agg["bar_count"] == 5].drop(columns=["bar_count"]).reset_index()
        if not agg.empty:
            frames.append(agg)

    if not frames:
        return pd.DataFrame(columns=cols)
    return pd.concat(frames, ignore_index=True)


def calculate_5m_pullback_indicators(df_5m: pd.DataFrame) -> pd.DataFrame:
    """Compute causal EMA(20), Wilder ATR(14), and session VWAP on 5-minute bars."""
    df = df_5m.copy()
    if df.empty:
        df["ema20"] = pd.Series(dtype=float)
        df["atr14"] = pd.Series(dtype=float)
        df["vwap"] = pd.Series(dtype=float)
        return df

    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()

    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = pd.to_numeric(df.get("volume", 0.0), errors="coerce").fillna(0.0)
    session_dates = df["time"].dt.date

    pv = typical_price * vol
    cum_pv = pv.groupby(session_dates).cumsum()
    cum_vol = vol.groupby(session_dates).cumsum()
    fallback_vwap = typical_price.groupby(session_dates).expanding().mean().reset_index(level=0, drop=True)
    df["vwap"] = np.where(cum_vol > 0, cum_pv / cum_vol, fallback_vwap)
    return df


def evaluate_5m_pullback_signal(df_5m: pd.DataFrame) -> Dict[str, Any]:
    """Enter LONG when price is in an uptrend above VWAP and bounces off EMA(20)/VWAP."""
    if len(df_5m) < PULLBACK_WARMUP_BARS:
        return {"signal": None, "ema20": np.nan, "atr14": np.nan, "vwap": np.nan}

    required = {"ema20", "atr14", "vwap"}
    enriched = df_5m if required.issubset(df_5m.columns) else calculate_5m_pullback_indicators(df_5m)
    curr = enriched.iloc[-1]
    prev = enriched.iloc[-2]

    bar_time = curr["time"].time()
    if bar_time > PULLBACK_LAST_ENTRY:
        return {
            "signal": None,
            "ema20": float(curr["ema20"]),
            "atr14": float(curr["atr14"]),
            "vwap": float(curr["vwap"]),
        }

    open_px = float(curr["open"])
    low_px = float(curr["low"])
    close_px = float(curr["close"])
    prev_low = float(prev["low"])
    prev_close = float(prev["close"])
    ema20 = float(curr["ema20"])
    atr14 = float(curr["atr14"])
    vwap = float(curr["vwap"])

    signal: Optional[str] = None
    if np.isfinite(atr14) and atr14 > 0 and np.isfinite(vwap) and np.isfinite(ema20):
        # 1. Uptrend regime: price and EMA(20) are holding above intraday VWAP
        in_uptrend = close_px > vwap and ema20 >= vwap
        # 2. Pullback: current or prior 5m bar dipped near EMA(20) or VWAP support
        support_zone = max(ema20, vwap) + (0.25 * atr14)
        pulled_back = min(low_px, prev_low) <= support_zone
        # 3. Bounce confirmation: green 5m candle reclaiming EMA(20) and prior close
        bounced = close_px > open_px and close_px > ema20 and close_px > prev_close

        if in_uptrend and pulled_back and bounced:
            signal = "LONG"

    return {
        "signal": signal,
        "ema20": ema20,
        "atr14": atr14,
        "vwap": vwap,
    }
