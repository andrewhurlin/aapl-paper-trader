from datetime import time

MAX_TRADES_PER_SESSION = 1
MAX_SHARES = 1
SESSION_START = time(9, 30)
LAST_ENTRY_TIME = time(15, 58)


class RiskManager:
    def __init__(self):
        self.trades_today = 0

    def can_enter(self, current_time, shares):
        if self.trades_today >= MAX_TRADES_PER_SESSION:
            return False

        if shares > MAX_SHARES or shares <= 0:
            return False

        if current_time < SESSION_START:
            return False

        if current_time > LAST_ENTRY_TIME:
            return False

        return True

    def record_entry(self):
        self.trades_today += 1

    def reset_session(self):
        self.trades_today = 0
