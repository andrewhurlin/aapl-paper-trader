import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
import pytest

import config
from paper_trader import run_backtest
from risk_manager import RiskManager
from strategy import calculate_indicators, evaluate_signal, get_signal
from tradier_client import TradierClient

NY_TZ = ZoneInfo(config.SESSION_TIMEZONE)


def _make_bars(closes, highs=None, lows=None, opens=None, gap_at_index=None):
    start = datetime(2026, 12, 3, 9, 30, tzinfo=NY_TZ)
    times = []
    current = start
    for idx in range(len(closes)):
        if gap_at_index is not None and idx == gap_at_index:
            current += timedelta(minutes=2)  # Simulate a 1-minute missing bar gap
        times.append(current)
        current += timedelta(minutes=1)

    closes = list(closes)
    opens = list(opens) if opens is not None else closes
    highs = list(highs) if highs is not None else [c + 0.10 for c in closes]
    lows = list(lows) if lows is not None else [c - 0.10 for c in closes]

    return pd.DataFrame(
        {
            "time": times,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": [1000] * len(closes),
        }
    )


def test_ema_and_wilder_atr_math():
    df = _make_bars(
        closes=[100.0, 102.0, 101.0],
        highs=[101.0, 103.0, 102.0],
        lows=[99.0, 100.0, 100.0],
    )
    out = calculate_indicators(df)

    # EMA7 (alpha=0.25): 100 -> 0.25*102 + 0.75*100 = 100.5 -> 0.25*101 + 0.75*100.5 = 100.625
    assert np.isclose(out["ema7"].iloc[0], 100.0)
    assert np.isclose(out["ema7"].iloc[1], 100.5)
    assert np.isclose(out["ema7"].iloc[2], 100.625)

    # True Range: [2.0, max(3.0, 3.0, 0.0)=3.0, max(2.0, 0.0, 2.0)=2.0]
    # Wilder ATR (alpha=0.05): 2.0 -> 0.05*3.0 + 0.95*2.0 = 2.05 -> 0.05*2.0 + 0.95*2.05 = 2.0475
    assert np.isclose(out["atr20"].iloc[0], 2.0)
    assert np.isclose(out["atr20"].iloc[1], 2.05)
    assert np.isclose(out["atr20"].iloc[2], 2.0475)


def test_zero_atr_does_not_trigger_false_signal():
    # Flat high==low==close produces atr20 == 0 on bar 0; bar 1 jumps with zero range
    df = _make_bars(
        closes=[100.0, 105.0],
        highs=[100.0, 105.0],
        lows=[100.0, 105.0],
    )
    res = evaluate_signal(df)
    assert res["signal"] is None


def test_streak_resets_across_missing_minute_gap():
    df = _make_bars(closes=[100.0, 101.0, 102.0, 103.0], gap_at_index=2)
    out = calculate_indicators(df)
    assert list(out["streak"]) == [0, 1, 0, 1]


def test_causal_no_lookahead():
    warmup = max(config.MIN_WARMUP_BARS, 2)
    closes = [100.0] * (warmup - 1) + [100.0, 100.2, 100.5, 101.2, 102.4, 101.0, 99.5]
    full_df = _make_bars(closes)
    for i in range(1, len(full_df)):
        prefix_sig = get_signal(full_df.iloc[: i + 1])
        full_slice_sig = get_signal(calculate_indicators(full_df).iloc[: i + 1])
        assert prefix_sig == full_slice_sig


def test_long_only_and_cash_guard():
    risk = RiskManager(starting_balance=200.0)
    t = datetime(2026, 12, 3, 10, 0, tzinfo=NY_TZ)

    assert risk.can_enter(t, shares=1, price=195.0, side="LONG") is True
    assert risk.can_enter(t, shares=1, price=205.0, side="LONG") is False
    assert risk.can_enter(t, shares=1, price=195.0, side="SHORT") is False


def test_backtest_end_to_end(tmp_path):
    warmup = max(config.MIN_WARMUP_BARS, 2)
    df = _make_bars(
        closes=[100.0] * (warmup - 1) + [100.1, 100.4, 102.5],
        opens=[100.0] * (warmup - 1) + [100.0, 100.1, 100.5],
        highs=[100.1] * (warmup - 1) + [100.2, 100.5, 102.6],
        lows=[99.9] * (warmup - 1) + [100.0, 100.1, 100.4],
    )
    df["session"] = "2026-12-03"
    log_path = tmp_path / "bt.csv"

    stats = run_backtest(df, starting_balance=294.0, log_file=log_path)
    assert stats["total_trades"] == 1
    assert stats["winning_trades"] == 1
    # Gross = 102.5 - 100.5 = 2.00; costs = 0.01 -> Net = 1.99
    assert np.isclose(stats["total_net_pnl"], 1.99)


def test_live_order_endpoint_locked_by_default():
    client = TradierClient(token="test_token", account_id="12345", use_sandbox=False)
    with pytest.raises(RuntimeError, match="live order execution is locked"):
        client.place_equity_order(symbol="AAPL", side="buy", quantity=1)
