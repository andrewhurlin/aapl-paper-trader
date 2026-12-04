from datetime import time
from pathlib import Path

# Strategy parameters
SYMBOL = "AAPL"
EMA_SPAN = 7
EMA_ALPHA = 0.25
ATR_PERIOD = 20
ATR_ALPHA = 1.0 / ATR_PERIOD      # 0.05 (Wilder's smoothing)
SIGNAL_THRESHOLD = 0.89533584
REQUIRED_STREAK = 2
MIN_WARMUP_BARS = 20
LONG_ONLY = True                  # Disables SHORT signals

# Account & costs
STARTING_BALANCE = 1000.00
SHARES_PER_TRADE = 1
MAX_TRADES_PER_SESSION = 1
ROUND_TRIP_COST_PER_SHARE = 0.01
DEFAULT_SLIPPAGE_PER_SHARE = 0.00

# Market session (Eastern Time)
SESSION_TIMEZONE = "America/New_York"
BAR_INTERVAL = "1min"
EXPECTED_BAR_SECONDS = 60
SESSION_START = time(9, 30)
LAST_ENTRY_TIME = time(15, 58)
SESSION_END = time(16, 0)

# Risk limits
ENFORCE_CASH_BALANCE = True
MAX_DAILY_LOSS = 25.00
MAX_DRAWDOWN_PCT = 0.20

# Tradier API & safety locks
TRADIER_MARKET_DATA_URL = "https://api.tradier.com/v1"
TRADIER_SANDBOX_URL = "https://sandbox.tradier.com/v1"
REQUEST_TIMEOUT_SECONDS = 15
MAX_RETRIES = 3
PAPER_MODE = True
LIVE_TRADING_ENABLED = False

# File paths
DATA_DIR = Path("data")
CACHE_DIR = DATA_DIR / "bars_cache"
BACKTEST_LOG_FILE = DATA_DIR / "backtest_trades.csv"
PAPER_LOG_FILE = DATA_DIR / "paper_trades.csv"
