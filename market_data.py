from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

import pandas as pd
import requests

import config
from tradier_client import TradierClient

NY_TZ = ZoneInfo(config.SESSION_TIMEZONE)
BAR_COLUMNS = ["time", "open", "high", "low", "close", "volume"]
DAILY_COLUMNS = ["date", "time", "open", "high", "low", "close", "volume"]


def _cache_dir() -> Path:
    path = Path(getattr(config, "CACHE_DIR", "data/cache"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def bars_to_dataframe(raw_bars: List[Dict[str, Any]]) -> pd.DataFrame:
    """Convert raw Tradier timesales dicts into a clean, sorted, timezone-aware DataFrame."""
    if not raw_bars:
        return pd.DataFrame(columns=BAR_COLUMNS)

    df = pd.DataFrame(raw_bars)
    ts_col = "time" if "time" in df.columns else "timestamp"
    if ts_col not in df.columns:
        return pd.DataFrame(columns=BAR_COLUMNS)

    parsed_time = pd.to_datetime(df[ts_col], errors="coerce")
    if parsed_time.dt.tz is None:
        parsed_time = parsed_time.dt.tz_localize(NY_TZ)
    else:
        parsed_time = parsed_time.dt.tz_convert(NY_TZ)

    out = pd.DataFrame(
        {
            "time": parsed_time,
            "open": pd.to_numeric(df.get("open"), errors="coerce"),
            "high": pd.to_numeric(df.get("high"), errors="coerce"),
            "low": pd.to_numeric(df.get("low"), errors="coerce"),
            "close": pd.to_numeric(df.get("close"), errors="coerce"),
            "volume": pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0.0),
        }
    )
    out = (
        out.dropna(subset=["time", "open", "high", "low", "close"])
        .drop_duplicates(subset=["time"])
        .sort_values("time")
        .reset_index(drop=True)
    )
    return out


def fetch_session_bars(
    session_date: str | date,
    symbol: str = config.SYMBOL,
    client: Optional[TradierClient] = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch regular-session 1-minute bars for a single trading date (YYYY-MM-DD)."""
    day_str = (
        session_date.isoformat()
        if isinstance(session_date, date)
        else str(session_date)
    )
    cache_file = _cache_dir() / f"{symbol}_{day_str}_1m.csv"

    if use_cache and cache_file.exists():
        cached = pd.read_csv(cache_file)
        if not cached.empty:
            cached["time"] = pd.to_datetime(cached["time"], utc=True).dt.tz_convert(NY_TZ)
            return cached[BAR_COLUMNS]

    api = client or TradierClient()
    start_ts = f"{day_str} {config.MARKET_OPEN.strftime('%H:%M')}"
    end_ts = f"{day_str} {config.MARKET_CLOSE.strftime('%H:%M')}"
    raw = api.get_timesales(
        symbol=symbol,
        interval=config.BAR_INTERVAL,
        start=start_ts,
        end=end_ts,
        session_filter="open",
    )
    df = bars_to_dataframe(raw)

    if not df.empty:
        open_t = config.MARKET_OPEN
        close_t = config.MARKET_CLOSE
        t_only = df["time"].dt.time
        df = df[(t_only >= open_t) & (t_only <= close_t)].reset_index(drop=True)
        if use_cache and not df.empty:
            df.to_csv(cache_file, index=False)

    return df


def fetch_multi_session_bars(
    start_date: str | date,
    end_date: str | date,
    symbol: str = config.SYMBOL,
    client: Optional[TradierClient] = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch and concatenate regular-session 1-minute bars across a date range."""
    start_d = (
        start_date
        if isinstance(start_date, date)
        else date.fromisoformat(str(start_date))
    )
    end_d = (
        end_date
        if isinstance(end_date, date)
        else date.fromisoformat(str(end_date))
    )

    api = client or TradierClient()
    frames: List[pd.DataFrame] = []
    current = start_d

    while current <= end_d:
        if current.weekday() < 5:
            try:
                day_df = fetch_session_bars(
                    session_date=current,
                    symbol=symbol,
                    client=api,
                    use_cache=use_cache,
                )
            except requests.HTTPError:
                day_df = pd.DataFrame(columns=BAR_COLUMNS)

            if not day_df.empty:
                day_df = day_df.copy()
                day_df["session"] = current.isoformat()
                frames.append(day_df)
        current += timedelta(days=1)

    if not frames:
        return pd.DataFrame(columns=BAR_COLUMNS + ["session"])

    return pd.concat(frames, ignore_index=True)


def fetch_daily_bars(
    start_date: str | date,
    end_date: str | date,
    symbol: str = config.SYMBOL,
    client: Optional[TradierClient] = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch historical daily OHLCV bars across multi-year date ranges."""
    start_str = (
        start_date.isoformat()
        if isinstance(start_date, date)
        else str(start_date)
    )
    end_str = (
        end_date.isoformat()
        if isinstance(end_date, date)
        else str(end_date)
    )
    cache_file = _cache_dir() / f"{symbol}_daily_{start_str}_{end_str}.csv"

    if use_cache and cache_file.exists():
        cached = pd.read_csv(cache_file)
        if not cached.empty:
            cached["date"] = cached["date"].astype(str)
            cached["time"] = pd.to_datetime(cached["time"], utc=True).dt.tz_convert(NY_TZ)
            return cached[DAILY_COLUMNS]

    api = client or TradierClient()
    raw_days = api.get_history(
        symbol=symbol,
        interval="daily",
        start=start_str,
        end=end_str,
    )
    if not raw_days:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    df = pd.DataFrame(raw_days)
    if "date" not in df.columns:
        return pd.DataFrame(columns=DAILY_COLUMNS)

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    close_times = (parsed_dates + pd.Timedelta(hours=16)).dt.tz_localize(NY_TZ)

    out = pd.DataFrame(
        {
            "date": parsed_dates.dt.strftime("%Y-%m-%d"),
            "time": close_times,
            "open": pd.to_numeric(df.get("open"), errors="coerce"),
            "high": pd.to_numeric(df.get("high"), errors="coerce"),
            "low": pd.to_numeric(df.get("low"), errors="coerce"),
            "close": pd.to_numeric(df.get("close"), errors="coerce"),
            "volume": pd.to_numeric(df.get("volume", 0), errors="coerce").fillna(0.0),
        }
    )
    out = (
        out.dropna(subset=["date", "time", "open", "high", "low", "close"])
        .drop_duplicates(subset=["date"])
        .sort_values("date")
        .reset_index(drop=True)
    )

    if use_cache and not out.empty:
        out.to_csv(cache_file, index=False)

    return out
