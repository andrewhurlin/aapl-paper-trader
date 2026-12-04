import os
import time
from typing import Any, Dict, List, Optional

import requests
from dotenv import load_dotenv
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import config

load_dotenv()


class TradierClient:
    """Unified Tradier client with read-only market data and gated order execution."""

    def __init__(
        self,
        token: Optional[str] = None,
        account_id: Optional[str] = None,
        use_sandbox: bool = False,
    ) -> None:
        self.use_sandbox = use_sandbox

        if use_sandbox:
            raw_token = token or os.getenv("TRADIER_SANDBOX_TOKEN") or os.getenv("TRADIER_TOKEN")
            raw_account = account_id or os.getenv("TRADIER_SANDBOX_ACCOUNT_ID") or os.getenv("TRADIER_ACCOUNT_ID")
            self.base_url = config.TRADIER_SANDBOX_URL
        else:
            raw_token = token or os.getenv("TRADIER_TOKEN")
            raw_account = account_id or os.getenv("TRADIER_ACCOUNT_ID")
            self.base_url = config.TRADIER_MARKET_DATA_URL

        self.token = (raw_token or "").strip()
        self.account_id = (raw_account or "").strip()

        if not self.token:
            raise ValueError("Missing Tradier API token in environment variables.")

        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/json",
            }
        )

        # Retry transient errors on idempotent GET requests only (never auto-retry POST orders)
        retry = Retry(
            total=config.MAX_RETRIES,
            backoff_factor=0.5,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(["GET"]),
        )
        adapter = HTTPAdapter(max_retries=retry)
        self.session.mount("https://", adapter)

    def _guard_execution(self, method: str, endpoint: str) -> None:
        is_live_endpoint = self.base_url == config.TRADIER_MARKET_DATA_URL
        if method.upper() != "GET" and is_live_endpoint:
            if config.PAPER_MODE or not config.LIVE_TRADING_ENABLED:
                raise RuntimeError(
                    f"Blocked {method} {endpoint}: live order execution is locked "
                    "(PAPER_MODE=True or LIVE_TRADING_ENABLED=False)."
                )

    def _request(
        self,
        method: str,
        endpoint: str,
        params: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self._guard_execution(method, endpoint)
        url = f"{self.base_url}{endpoint}"

        response = self.session.request(
            method=method.upper(),
            url=url,
            params=params,
            data=data,
            timeout=config.REQUEST_TIMEOUT_SECONDS,
        )

        remaining = response.headers.get("X-Ratelimit-Available")
        if remaining is not None and remaining.isdigit() and int(remaining) < 5:
            time.sleep(1.0)

        response.raise_for_status()
        payload = response.json()

        if isinstance(payload, dict) and "fault" in payload:
            raise RuntimeError(f"Tradier API fault on {endpoint}: {payload['fault']}")

        return payload

    def _require_account_id(self) -> str:
        if not self.account_id:
            raise ValueError("Missing Tradier account ID in environment variables.")
        return self.account_id

    # --- Market Data & Schedule ---

    def get_quote(self, symbol: str = config.SYMBOL) -> Dict[str, Any]:
        payload = self._request("GET", "/markets/quotes", params={"symbols": symbol})
        quote = payload.get("quotes", {}).get("quote")
        if not quote:
            raise ValueError(f"No quote returned for {symbol}: {payload}")
        return quote

    def get_timesales(
        self,
        symbol: str = config.SYMBOL,
        interval: str = config.BAR_INTERVAL,
        start: Optional[str] = None,
        end: Optional[str] = None,
        session_filter: str = "open",
    ) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {
            "symbol": symbol,
            "interval": interval,
            "session_filter": session_filter,
        }
        if start:
            params["start"] = start
        if end:
            params["end"] = end

        payload = self._request("GET", "/markets/timesales", params=params)
        series = payload.get("series")
        if not series or not series.get("data"):
            return []
        bars = series["data"]
        return [bars] if isinstance(bars, dict) else bars

    def get_market_clock(self) -> Dict[str, Any]:
        payload = self._request("GET", "/markets/clock")
        return payload.get("clock", {})

    def get_market_calendar(self, month: int, year: int) -> List[Dict[str, Any]]:
        payload = self._request("GET", "/markets/calendar", params={"month": month, "year": year})
        days = payload.get("calendar", {}).get("days", {}).get("day", [])
        return [days] if isinstance(days, dict) else days

    # --- Account Reconciliation & Orders ---

    def get_balances(self) -> Dict[str, Any]:
        acct = self._require_account_id()
        payload = self._request("GET", f"/accounts/{acct}/balances")
        return payload.get("balances", {})

    def get_positions(self) -> List[Dict[str, Any]]:
        acct = self._require_account_id()
        payload = self._request("GET", f"/accounts/{acct}/positions")
        positions = payload.get("positions")
        if not positions or positions == "null":
            return []
        items = positions.get("position", [])
        return [items] if isinstance(items, dict) else items

    def get_orders(self, include_tags: bool = True) -> List[Dict[str, Any]]:
        acct = self._require_account_id()
        params = {"includeTags": "true" if include_tags else "false"}
        payload = self._request("GET", f"/accounts/{acct}/orders", params=params)
        orders = payload.get("orders")
        if not orders or orders == "null":
            return []
        items = orders.get("order", [])
        return [items] if isinstance(items, dict) else items

    def get_order(self, order_id: int | str) -> Dict[str, Any]:
        acct = self._require_account_id()
        payload = self._request("GET", f"/accounts/{acct}/orders/{order_id}")
        return payload.get("order", {})

    def place_equity_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        order_type: str = "market",
        duration: str = "day",
        tag: Optional[str] = None,
        preview: bool = False,
    ) -> Dict[str, Any]:
        acct = self._require_account_id()
        if side not in ("buy", "sell"):
            raise ValueError(f"Invalid order side '{side}'. LONG-only mode allows 'buy' or 'sell'.")
        if quantity < 1:
            raise ValueError("Order quantity must be at least 1.")

        form_data: Dict[str, Any] = {
            "class": "equity",
            "symbol": symbol,
            "side": side,
            "quantity": str(quantity),
            "type": order_type,
            "duration": duration,
        }
        if tag:
            form_data["tag"] = tag
        if preview:
            form_data["preview"] = "true"

        payload = self._request("POST", f"/accounts/{acct}/orders", data=form_data)
        return payload.get("order", payload)


if __name__ == "__main__":
    client = TradierClient()
    quote = client.get_quote(config.SYMBOL)
    print(f"{config.SYMBOL} last={quote.get('last')} bid={quote.get('bid')} ask={quote.get('ask')}")
