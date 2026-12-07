import requests
from config import BASE_URL, HTTP_TIMEOUT

class KCEXClient:
    """Public market-data adapter. No authenticated/order endpoints are used."""
    def __init__(self):
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "KCEX-Market-Structure-Alerts/1.0"})

    def _get_first(self, paths, params=None):
        errors = []
        for path in paths:
            try:
                r = self.session.get(BASE_URL + path, params=params, timeout=HTTP_TIMEOUT)
                r.raise_for_status()
                data = r.json()
                if isinstance(data, dict) and data.get("success") is False:
                    errors.append(str(data))
                    continue
                if isinstance(data, dict) and str(data.get("code", "200000")) not in ("200000", "0", "200", "None"):
                    errors.append(str(data))
                    continue
                return data
            except Exception as exc:
                errors.append(f"{path}: {exc}")
        raise RuntimeError("KCEX public API endpoints unavailable: " + " | ".join(errors[-3:]))

    @staticmethod
    def _unwrap(data):
        if isinstance(data, dict):
            return data.get("data", data.get("result", data))
        return data

    def tickers(self):
        raw = self._get_first([
            "/fapi/v1/contract/ticker",
            "/api/v1/contract/ticker",
        ])
        data = self._unwrap(raw)
        if isinstance(data, dict):
            for key in ("data", "list", "ticker", "result"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
            else:
                data = [data]
        if not isinstance(data, list):
            raise RuntimeError("Unexpected ticker response format")
        return [self.normalize_ticker(x) for x in data if isinstance(x, dict)]

    @staticmethod
    def normalize_ticker(x):
        symbol = x.get("symbol") or x.get("contractCode") or x.get("contractName") or x.get("name")
        last = x.get("lastPrice", x.get("last", x.get("price", x.get("close", 0))))
        change = x.get("riseFallRate", x.get("changeRate", x.get("change", x.get("rose", 0))))
        turnover = x.get("amount24", x.get("quoteVolume", x.get("turnover", x.get("volValue", x.get("volume", 0)))))
        try:
            last = float(last or 0)
            change = float(str(change).replace("%", "") or 0)
            if abs(change) <= 1.5:
                change *= 100
            turnover = float(turnover or 0)
        except (TypeError, ValueError):
            last, change, turnover = 0.0, 0.0, 0.0
        raw_symbol = str(symbol or "")
        return {"symbol": raw_symbol.replace("-", "").replace("_", "").upper(),
                "api_symbol": raw_symbol, "last": last, "change_pct": change, "turnover": turnover}

    def klines(self, symbol, interval, limit=180):
        # KCEX's public futures interface has varied between compatible deployments.
        raw = self._get_first([
            f"/api/v1/contract/kline/{symbol}",
            f"/fapi/v1/contract/kline/{symbol}",
        ], params={"interval": interval, "limit": limit})
        data = self._unwrap(raw)
        if isinstance(data, dict) and "data" in data:
            data = data["data"]
        rows = []
        if isinstance(data, dict) and all(k in data for k in ("open", "high", "low", "close")):
            n = min(len(data["open"]), len(data["high"]), len(data["low"]), len(data["close"]))
            for i in range(n):
                rows.append({"time": _at(data.get("time", []), i),
                    "open": float(data["open"][i]), "high": float(data["high"][i]),
                    "low": float(data["low"][i]), "close": float(data["close"][i]),
                    "volume": float(_at(data.get("vol", data.get("volume", [])), i) or 0)})
        elif isinstance(data, list):
            for row in data:
                if isinstance(row, dict):
                    rows.append({"time": row.get("time", row.get("timestamp", 0)),
                        "open": float(row.get("open", 0)), "high": float(row.get("high", 0)),
                        "low": float(row.get("low", 0)), "close": float(row.get("close", 0)),
                        "volume": float(row.get("vol", row.get("volume", 0)) or 0)})
                elif isinstance(row, (list, tuple)) and len(row) >= 6:
                    # Common contract kline array: time, open, high, low, close, volume
                    rows.append({"time": row[0], "open": float(row[1]), "high": float(row[2]),
                        "low": float(row[3]), "close": float(row[4]), "volume": float(row[5])})
        rows = [r for r in rows if r["close"] > 0 and r["high"] >= r["low"]]
        rows.sort(key=lambda r: r["time"])
        return rows[-limit:]

def _at(values, i):
    return values[i] if isinstance(values, list) and i < len(values) else 0
