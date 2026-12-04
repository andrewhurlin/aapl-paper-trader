
import os
import requests

BASE_URL = "https://sandbox.tradier.com/v1"

class TradierClient:
    def __init__(self):
        self.token = os.getenv("TRADIER_TOKEN")

        if not self.token:
            raise ValueError("TRADIER_TOKEN is not configured")

        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {self.token}",
            "Accept": "application/json"
        })

    def get_quote(self, symbol="AAPL"):
        response = self.session.get(
            f"{BASE_URL}/markets/quotes",
            params={"symbols": symbol},
            timeout=15
        )

        response.raise_for_status()
        return response.json()

if __name__ == "__main__":
    client = TradierClient()
    print(client.get_quote("AAPL"))
