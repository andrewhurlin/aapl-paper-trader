from datetime import datetime, time
from typing import Optional, Tuple

import config


class RiskManager:
    """Enforces position state, cash limits, session windows, and loss circuit breakers."""

    def __init__(self, starting_balance: float = config.STARTING_BALANCE) -> None:
        self.starting_balance = float(starting_balance)
        self.current_balance = float(starting_balance)
        self.peak_balance = float(starting_balance)
        self.trades_today = 0
        self.daily_pnl = 0.0
        self.state = "FLAT"  # FLAT -> PENDING_ENTRY -> OPEN -> PENDING_EXIT -> FLAT
        self.halted = False
        self.halt_reason: Optional[str] = None
        self.last_rejection_reason: Optional[str] = None

    def reset_session(self) -> None:
        self.trades_today = 0
        self.daily_pnl = 0.0
        self.state = "FLAT"
        self.last_rejection_reason = None

    def halt(self, reason: str) -> None:
        self.halted = True
        self.halt_reason = reason

    def current_drawdown_pct(self) -> float:
        if self.peak_balance <= 0:
            return 0.0
        return max(0.0, (self.peak_balance - self.current_balance) / self.peak_balance)

    def check_entry(
        self,
        current_time: datetime | time,
        shares: int = config.SHARES_PER_TRADE,
        price: Optional[float] = None,
        side: str = "LONG",
        available_balance: Optional[float] = None,
    ) -> Tuple[bool, str]:
        if self.halted:
            return False, f"System halted: {self.halt_reason}"

        if self.state != "FLAT":
            return False, f"Cannot enter while position state is {self.state}"

        if config.LONG_ONLY and side != "LONG":
            return False, "LONG_ONLY mode enabled; SHORT entries blocked"

        if self.trades_today >= config.MAX_TRADES_PER_SESSION:
            return False, "Max trades per session reached"

        if shares < 1 or shares > config.SHARES_PER_TRADE:
            return False, f"Share count {shares} outside allowed range (1..{config.SHARES_PER_TRADE})"

        bar_time = current_time.time() if isinstance(current_time, datetime) else current_time
        if bar_time < config.SESSION_START or bar_time > config.LAST_ENTRY_TIME:
            return False, f"Time {bar_time} outside entry window"

        if self.daily_pnl <= -config.MAX_DAILY_LOSS:
            return False, f"Daily loss limit (${config.MAX_DAILY_LOSS:.2f}) reached"

        if self.current_drawdown_pct() >= config.MAX_DRAWDOWN_PCT:
            return False, f"Max drawdown ({config.MAX_DRAWDOWN_PCT:.0%}) reached"

        cash = available_balance if available_balance is not None else self.current_balance
        if config.ENFORCE_CASH_BALANCE and price is not None:
            required = (price * shares) + (config.ROUND_TRIP_COST_PER_SHARE * shares)
            if required > cash:
                return False, f"Insufficient cash: need ${required:.2f}, available ${cash:.2f}"

        return True, "OK"

    def can_enter(
        self,
        current_time: datetime | time,
        shares: int = config.SHARES_PER_TRADE,
        price: Optional[float] = None,
        side: str = "LONG",
        available_balance: Optional[float] = None,
    ) -> bool:
        allowed, reason = self.check_entry(
            current_time=current_time,
            shares=shares,
            price=price,
            side=side,
            available_balance=available_balance,
        )
        self.last_rejection_reason = None if allowed else reason
        return allowed

    def mark_pending_entry(self) -> None:
        self.state = "PENDING_ENTRY"

    def record_entry(self) -> None:
        self.trades_today += 1
        self.state = "OPEN"

    def mark_pending_exit(self) -> None:
        self.state = "PENDING_EXIT"

    def record_exit(self, net_pnl: float, new_balance: Optional[float] = None) -> None:
        self.daily_pnl += float(net_pnl)
        if new_balance is not None:
            self.current_balance = float(new_balance)
        else:
            self.current_balance += float(net_pnl)

        if self.current_balance > self.peak_balance:
            self.peak_balance = self.current_balance

        self.state = "FLAT"

    def cancel_pending(self, fallback_state: str = "FLAT") -> None:
        self.state = fallback_state
