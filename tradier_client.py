import os
import time
from typing import Any, Dict, List, Optional

import requests

import config


class TradierClient:
    """HTTP client for Tradier market data and account/order endpoints."""

    def __init__(
        self,
        token: Optional[str] = None,
        account_id: Optional[str] = None,
        use_sandbox: Optional[bool] = None,
        timeout: Optional[int] = None,
    ) -> None:
        default_paper = getattr(config, "PAPER_MODE", True)
        self.use_sandbox = default_paper if use_sandbox is None else bool(use_sandbox)

        sandbox_tok = (
            getattr(config, "TRADIER_SANDBOX_TOKEN", "")
            or os.getenv("TRADIER_SANDBOX_TOKEN", "")
        )
        live_tok = (
            getattr(config, "TRADIER_TOKEN", "")
            or os.getenv("TRADIER_TOKEN", "")
        )

        if self.use_sandbox:
            self.token = token or sandbox_tok or live_tok
            self.account_id = (
                account_id
                or getattr(config, "TRADIER_SANDBOX_ACCOUNT_ID", "")
                or os.getenv("TRADIER_SANDBOX_ACCOUNT_ID", "")
            )
            self.base_url = getattr(config, "SANDBOX_BASE_URL", "https://sandbox.tradier.com/v1")
        else:
            self.token = token or live_tok or sandbox_tok
            self.account_id = (
                account_id
                or getattr(config, "TRADIER_ACCOUNT_ID", "")
                or os.getenv("TRADIER_ACCOUNT_ID", "")
            )
            self.base_url = getattr(config, "LIVE_BASE_URL", "https://api.tradier.com/v1")

        self.data_base_url = getattr(config, "DATA_BASE_URL", "https://api.tradier.com/v1")
        self.timeout = int(
            timeout if timeout is not None else getattr(config, "REQUEST_TIMEOUT", 15)
        )
        self.max_retries = int(getattr(config, "MAX_RETRIES", 2))
        self.retry_backoff = float(getattr(config, "RETRY_BACKOFF_SECONDS", 1.0))

        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {self.token}",
                "Accept": "application/json",
            }
        )

    def _request(
        self,
        method: str,
        path: str,
        params: Optional[Dict[str, Any]] = None,
        data: Optional[Dict[str, Any]] = None,
        base_url: Optional[str] = None,
    ) -> Dict[str, Any]:
        target_base = (base_url or self.base_url).rstrip("/")
        url = f"{target_base}/{path.lstrip('/')}"
        last_err: Optional[Exception] = None

        for attempt in range(self.max_retries + 1):
            try:
                resp = self.session.request(
                    method=method.upper(),
                    url=url,
                    params=params,
                    data=data,
                    timeout=self.timeout,
                )
                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    if attempt < self.max_retries:
                        time.sleep(self.retry_backoff * (2**attempt))
                        continue
                resp.raise_for_status()
                return resp.json() if resp.content else {}
            except requests.RequestException as exc:
                last_err = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_backoff * (2**attempt))
                    continue
                raise

        if last_err:
            raise last_err
        return {}

    def _market_data_request(
        self,
        path: str,
        params: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Query market data, falling back to sandbox base_url if a sandbox token gets 401."""
        try:
            return self._request("GET", path, params=params, base_url=self.data_base_url)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 401 and self.base_url.rstrip("/") != self.data_base_url.rstrip("/"):
                return self._request("GET", path, params=params, base_url=self.base_url)
            raise

    def get_market_clock(self) -> Dict[str, Any]:
        payload = self._market_data_request("/markets/clock")
        return payload.get("clock", {})

    def get_market_calendar(self, month: int, year: int) -> List[Dict[str, Any]]:
        payload = self._market_data_request(
            "/markets/calendar",
            params={"month": month, "year": year},
        )
        days = payload.get("calendar", {}).get("days", {}).get("day", [])
        if isinstance(days, dict):
            return [days]
        return days or []

    def get_timesales(
        self,
        symbol: Optional[str] = None,
        interval: Optional[str] = None,
        start: Optional[str] = None,
        end: Optional[str] = None,
        session_filter: str = "open",
    ) -> List[Dict[str, Any]]:
        params: Dict[str, Any] = {
            "symbol": symbol or getattr(config, "SYMBOL", "AAPL"),
            "interval": interval or getattr(config, "BAR_INTERVAL", "1min"),
            "session_filter": session_filter,
        }
        if start:
            params["start"] = start
        if end:
            params["end"] = end

        payload = self._market_data_request("/markets/timesales", params=params)
        series = payload.get("series") or {}
        bars = series.get("data", [])
        if isinstance(bars, dict):
            return [bars]
        return bars or []

    def get_history(
        self,
        symbol: Optional[str] = None,
        interval: str = "daily",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch historical daily/weekly/monthly OHLCV bars from /markets/history."""
        params: Dict[str, Any] = {
            "symbol": symbol or getattr(config, "SYMBOL", "AAPL"),
            "interval": interval,
        }
        if start:
            params["start"] = start
        if end:
            params["end"] = end

        payload = self._market_data_request("/markets/history", params=params)
        history = payload.get("history") or {}
        days = history.get("day", [])
        if isinstance(days, dict):
            return [days]
        return days or []

    def get_quotes(self, symbols: Optional[str | List[str]] = None) -> List[Dict[str, Any]]:
        target = symbols if symbols is not None else getattr(config, "SYMBOL", "AAPL")
        sym_str = ",".join(target) if isinstance(target, list) else target
        payload = self._market_data_request(
            "/markets/quotes",
            params={"symbols": sym_str, "greeks": "false"},
        )
        quotes = payload.get("quotes") or {}
        items = quotes.get("quote", [])
        if isinstance(items, dict):
            return [items]
        return items or []

    def get_balances(self) -> Dict[str, Any]:
        if not self.account_id:
            raise ValueError("Missing Tradier account_id for balance lookup")
        payload = self._request("GET", f"/accounts/{self.account_id}/balances")
        return payload.get("balances", {})

    def get_positions(self) -> List[Dict[str, Any]]:
        if not self.account_id:
            raise ValueError("Missing Tradier account_id for positions lookup")
        payload = self._request("GET", f"/accounts/{self.account_id}/positions")
        positions = payload.get("positions")
        if not positions or positions == "null":
            return []
        items = positions.get("position", [])
        if isinstance(items, dict):
            return [items]
        return items or []

    def get_orders(self, include_tags: bool = True) -> List[Dict[str, Any]]:
        if not self.account_id:
            raise ValueError("Missing Tradier account_id for orders lookup")
        payload = self._request(
            "GET",
            f"/accounts/{self.account_id}/orders",
            params={"includeTags": str(include_tags).lower()},
        )
        orders = payload.get("orders")
        if not orders or orders == "null":
            return []
        items = orders.get("order", [])
        if isinstance(items, dict):
            return [items]
        return items or []

    def get_order(self, order_id: int | str) -> Dict[str, Any]:
        if not self.account_id:
            raise ValueError("Missing Tradier account_id for single order lookup")
        payload = self._request("GET", f"/accounts/{self.account_id}/orders/{order_id}")
        return payload.get("order", {})

    def place_equity_order(
        self,
        symbol: str,
        side: str,
        quantity: int,
        order_type: str = "market",
        duration: str = "day",
        price: Optional[float] = None,
        tag: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not self.use_sandbox and not getattr(config, "LIVE_TRADING_ENABLED", False):
            raise RuntimeError(
                "Blocked: live order execution is locked (LIVE_TRADING_ENABLED=False)."
            )
        if not self.account_id:
            raise ValueError("Missing Tradier account_id for order submission")

        form: Dict[str, Any] = {
            "class": "equity",
            "symbol": symbol,
            "side": side,
            "quantity": int(quantity),
            "type": order_type,
            "duration": duration,
        }
        if price is not None:
            form["price"] = float(price)
        if tag:
            form["tag"] = tag

        payload = self._request("POST", f"/accounts/{self.account_id}/orders", data=form)
        return payload.get("order", {})


if __name__ == "__main__":
    client = TradierClient()
    clock = client.get_market_clock()
    sym = getattr(config, "SYMBOL", "AAPL")
    quotes = client.get_quotes(sym)
    last_px = quotes[0].get("last") if quotes else "N/A"
    print(f"Tradier OK | Market={clock.get('state')} | {sym} last={last_px}")

