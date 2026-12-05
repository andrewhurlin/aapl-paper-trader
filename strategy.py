from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

import config

DAILY_WARMUP_BARS = 200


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


def calculate_daily_rsi2_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal Wilder RSI(2), SMA(5), SMA(200), and Wilder ATR(14) on daily bars."""
    out = df.copy()
    if out.empty:
        out["rsi2"] = pd.Series(dtype=float)
        out["sma5"] = pd.Series(dtype=float)
        out["sma200"] = pd.Series(dtype=float)
        out["atr14"] = pd.Series(dtype=float)
        return out

    # Wilder 2-period RSI (alpha = 1/2)
    delta = out["close"].diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=0.5, adjust=False).mean()
    avg_loss = loss.ewm(alpha=0.5, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi2 = 100.0 - (100.0 / (1.0 + rs))
    rsi2 = np.where(avg_loss == 0.0, np.where(avg_gain > 0.0, 100.0, 50.0), rsi2)
    out["rsi2"] = rsi2

    # Short-term exit average & long-term trend average
    out["sma5"] = out["close"].rolling(window=5, min_periods=5).mean()
    out["sma200"] = out["close"].rolling(window=200, min_periods=200).mean()

    # Wilder ATR(14) for protective swing stop-loss
    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    return out


def evaluate_daily_rsi2_signal(
    df: pd.DataFrame,
    rsi_entry_threshold: float = 10.0,
) -> Dict[str, Any]:
    """Evaluate the latest daily bar for a Connors-style RSI(2) uptrend pullback."""
    if len(df) < DAILY_WARMUP_BARS:
        return {
            "signal": None,
            "rsi2": np.nan,
            "sma5": np.nan,
            "sma200": np.nan,
            "atr14": np.nan,
        }

    required = {"rsi2", "sma5", "sma200", "atr14"}
    enriched = df if required.issubset(df.columns) else calculate_daily_rsi2_indicators(df)
    last = enriched.iloc[-1]

    close = float(last["close"])
    rsi2 = float(last["rsi2"])
    sma5 = float(last["sma5"])
    sma200 = float(last["sma200"])
    atr14 = float(last["atr14"])

    signal: Optional[str] = None
    if (
        np.isfinite(rsi2)
        and np.isfinite(sma5)
        and np.isfinite(sma200)
        and np.isfinite(atr14)
        and atr14 > 0
    ):
        # Uptrend filter + oversold dip below SMA(5)
        if close > sma200 and close < sma5 and rsi2 < rsi_entry_threshold:
            signal = "LONG"

    return {
        "signal": signal,
        "rsi2": rsi2,
        "sma5": sma5,
        "sma200": sma200,
        "atr14": atr14,
    }
