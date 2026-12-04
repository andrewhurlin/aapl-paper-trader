from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

import config
from tradier_client import TradierClient

NY_TZ = ZoneInfo(config.SESSION_TIMEZONE)


def _normalize_bars(raw_bars: List[dict]) -> pd.DataFrame:
    """Convert raw Tradier timesales records into a validated, ET-localized DataFrame."""
    columns = ["time", "open", "high", "low", "close", "volume"]
    if not raw_bars:
        return pd.DataFrame(columns=columns)

    df = pd.DataFrame(raw_bars)
    required = ["time", "open", "high", "low", "close"]
    if not all(col in df.columns for col in required):
        return pd.DataFrame(columns=columns)

    if "volume" not in df.columns:
        df["volume"] = 0

    df = df[columns].copy()
    ts = pd.to_datetime(df["time"], errors="coerce")
    if ts.dt.tz is None:
        ts = ts.dt.tz_localize(NY_TZ, ambiguous="NaT", nonexistent="NaT")
    else:
        ts = ts.dt.tz_convert(NY_TZ)
    df["time"] = ts

    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["time", "open", "high", "low", "close"])

    # Enforce valid positive OHLC relationships
    valid_ohlc = (
        (df["open"] > 0)
        & (df["high"] > 0)
        & (df["low"] > 0)
        & (df["close"] > 0)
        & (df["high"] >= df["low"])
        & (df["high"] >= df["open"])
        & (df["high"] >= df["close"])
        & (df["low"] <= df["open"])
        & (df["low"] <= df["close"])
    )
    df = df[valid_ohlc]

    # Restrict strictly to regular session bars (09:30 <= bar < 16:00 ET)
    bar_times = df["time"].dt.time
    df = df[(bar_times >= config.SESSION_START) & (bar_times < config.SESSION_END)]

    df = (
        df.sort_values("time")
        .drop_duplicates(subset=["time"], keep="last")
        .reset_index(drop=True)
    )
    return df


def validate_session_continuity(df: pd.DataFrame) -> Tuple[bool, int]:
    """Return (is_fully_continuous, number_of_minute_gaps) for a single session."""
    if len(df) < 2:
        return True, 0
    diffs = df["time"].diff().dt.total_seconds().iloc[1:]
    gaps = int((diffs != config.EXPECTED_BAR_SECONDS).sum())
    return gaps == 0, gaps


def fetch_intraday_bars(
    symbol: str = config.SYMBOL,
    start: Optional[str] = None,
    end: Optional[str] = None,
    client: Optional[TradierClient] = None,
) -> pd.DataFrame:
    """Fetch and normalize 1-minute bars for an explicit start/end window."""
    api = client or TradierClient()
    raw = api.get_timesales(
        symbol=symbol,
        interval=config.BAR_INTERVAL,
        start=start,
        end=end,
        session_filter="open",
    )
    return _normalize_bars(raw)


def _cache_path(symbol: str, session_day: date) -> Path:
    return config.CACHE_DIR / f"{symbol}_{session_day.isoformat()}.csv"


def fetch_session_bars(
    session_day: date | str,
    symbol: str = config.SYMBOL,
    client: Optional[TradierClient] = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch a single trading session's 1-minute bars, caching completed days locally."""
    if isinstance(session_day, str):
        session_day = date.fromisoformat(session_day)

    today_ny = datetime.now(NY_TZ).date()
    is_historical = session_day < today_ny
    cache_file = _cache_path(symbol, session_day)

    if use_cache and is_historical and cache_file.exists() and cache_file.stat().st_size > 0:
        cached = pd.read_csv(cache_file)
        return _normalize_bars(cached.to_dict(orient="records"))

    start_str = f"{session_day.isoformat()} 09:30"
    end_str = f"{session_day.isoformat()} 16:00"
    df = fetch_intraday_bars(symbol=symbol, start=start_str, end=end_str, client=client)

    if use_cache and is_historical and not df.empty:
        config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
        to_save = df.copy()
        to_save["time"] = to_save["time"].dt.strftime("%Y-%m-%d %H:%M:%S%z")
        to_save.to_csv(cache_file, index=False)

    return df


def get_open_trading_days(
    start_date: date | str,
    end_date: date | str,
    client: Optional[TradierClient] = None,
) -> List[date]:
    """Query Tradier's market calendar to return valid NYSE open trading dates."""
    if isinstance(start_date, str):
        start_date = date.fromisoformat(start_date)
    if isinstance(end_date, str):
        end_date = date.fromisoformat(end_date)

    api = client or TradierClient()
    open_days: List[date] = []

    cursor = date(start_date.year, start_date.month, 1)
    while cursor <= end_date:
        calendar_days = api.get_market_calendar(month=cursor.month, year=cursor.year)
        for item in calendar_days:
            if item.get("status") == "open":
                day_val = date.fromisoformat(item["date"])
                if start_date <= day_val <= end_date:
                    open_days.append(day_val)

        if cursor.month == 12:
            cursor = date(cursor.year + 1, 1, 1)
        else:
            cursor = date(cursor.year, cursor.month + 1, 1)

    return sorted(open_days)


def fetch_multi_session_bars(
    start_date: date | str,
    end_date: date | str,
    symbol: str = config.SYMBOL,
    client: Optional[TradierClient] = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch 1-minute bars across all open trading sessions in a date range."""
    api = client or TradierClient()
    trading_days = get_open_trading_days(start_date, end_date, client=api)

    frames: List[pd.DataFrame] = []
    for day_val in trading_days:
        df_day = fetch_session_bars(
            session_day=day_val,
            symbol=symbol,
            client=api,
            use_cache=use_cache,
        )
        if not df_day.empty:
            df_day = df_day.copy()
            df_day["session"] = day_val.isoformat()
            frames.append(df_day)

    if not frames:
        return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume", "session"])

    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    api_client = TradierClient()
    end_dt = datetime.now(NY_TZ).date() - timedelta(days=1)
    start_dt = end_dt - timedelta(days=7)
    bars = fetch_multi_session_bars(start_dt, end_dt, client=api_client)
    print(f"Fetched {len(bars)} bars across {bars['session'].nunique() if not bars.empty else 0} sessions.")
