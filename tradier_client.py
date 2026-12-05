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
        timeout: int = config.REQUEST_TIMEOUT,
    ) -> None:
        self.use_sandbox = config.PAPER_MODE if use_sandbox is None else bool(use_sandbox)
        if self.use_sandbox:
            self.token = token or config.TRADIER_SANDBOX_TOKEN or config.TRADIER_TOKEN
            self.account_id = account_id or config.TRADIER_SANDBOX_ACCOUNT_ID
            self.base_url = config.SANDBOX_BASE_URL
        else:
            self.token = token or config.TRADIER_TOKEN
            self.account_id = account_id or config.TRADIER_ACCOUNT_ID
            self.base_url = config.LIVE_BASE_URL

        self.timeout = timeout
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

        for attempt in range(config.MAX_RETRIES + 1):
            try:
                resp = self.session.request(
                    method=method.upper(),
                    url=url,
                    params=params,
                    data=data,
                    timeout=self.timeout,
                )
                if resp.status_code == 429 or 500 <= resp.status_code < 600:
                    if attempt < config.MAX_RETRIES:
                        time.sleep(config.RETRY_BACKOFF_SECONDS * (2**attempt))
                        continue
                resp.raise_for_status()
                return resp.json() if resp.content else {}
            except requests.RequestException as exc:
                last_err = exc
                if attempt < config.MAX_RETRIES:
                    time.sleep(config.RETRY_BACKOFF_SECONDS * (2**attempt))
                    continue
                raise

        if last_err:
            raise last_err
        return {}

    def get_market_clock(self) -> Dict[str, Any]:
        payload = self._request("GET", "/markets/clock", base_url=config.DATA_BASE_URL)
        return payload.get("clock", {})

    def get_market_calendar(self, month: int, year: int) -> List[Dict[str, Any]]:
        payload = self._request(
            "GET",
            "/markets/calendar",
            params={"month": month, "year": year},
            base_url=config.DATA_BASE_URL,
        )
        days = payload.get("calendar", {}).get("days", {}).get("day", [])
        if isinstance(days, dict):
            return [days]
        return days or []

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

        payload = self._request(
            "GET",
            "/markets/timesales",
            params=params,
            base_url=config.DATA_BASE_URL,
        )
        series = payload.get("series") or {}
        bars = series.get("data", [])
        if isinstance(bars, dict):
            return [bars]
        return bars or []

    def get_history(
        self,
        symbol: str = config.SYMBOL,
        interval: str = "daily",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Fetch historical daily/weekly/monthly OHLCV bars from /markets/history."""
        params: Dict[str, Any] = {
            "symbol": symbol,
            "interval": interval,
        }
        if start:
            params["start"] = start
        if end:
            params["end"] = end

        payload = self._request(
            "GET",
            "/markets/history",
            params=params,
            base_url=config.DATA_BASE_URL,
        )
        history = payload.get("history") or {}
        days = history.get("day", [])
        if isinstance(days, dict):
            return [days]
        return days or []

    def get_quotes(self, symbols: str | List[str] = config.SYMBOL) -> List[Dict[str, Any]]:
        sym_str = ",".join(symbols) if isinstance(symbols, list) else symbols
        payload = self._request(
            "GET",
            "/markets/quotes",
            params={"symbols": sym_str, "greeks": "false"},
            base_url=config.DATA_BASE_URL,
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
        if not self.use_sandbox and not config.LIVE_TRADING_ENABLED:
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
    client = TradierClient(use_sandbox=False)
    clock = client.get_market_clock()
    quotes = client.get_quotes(config.SYMBOL)
    last_px = quotes[0].get("last") if quotes else "N/A"
    print(f"Tradier OK | Market={clock.get('state')} | {config.SYMBOL} last={last_px}")
