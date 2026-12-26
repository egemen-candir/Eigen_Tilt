"""Massive API client with Seahorse keyring auth, pagination, and resilient retries."""

from __future__ import annotations

import logging
import os
import subprocess
import threading
import time
from datetime import date
from typing import Any

import requests
from requests.adapters import HTTPAdapter

logger = logging.getLogger(__name__)

MASSIVE_BASE_URL = "https://api.massive.com"


def load_massive_api_key(
    application: str = "eigentilt",
    credential: str = "massive-api-key",
) -> str:
    """Resolve Massive API key from environment variable or GNOME Seahorse keyring."""
    env_key = os.environ.get("MASSIVE_API_KEY", "").strip()
    if env_key:
        return env_key

    try:
        key = subprocess.check_output(
            [
                "secret-tool",
                "lookup",
                "application",
                application,
                "credential",
                credential,
            ],
            text=True,
            stderr=subprocess.PIPE,
            timeout=10,
        ).strip()
    except FileNotFoundError as exc:
        raise RuntimeError(
            "secret-tool not found and MASSIVE_API_KEY is unset. "
            "Install libsecret-tools or set MASSIVE_API_KEY."
        ) from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Failed to retrieve Massive API key from Seahorse "
            f"(application={application}, credential={credential}): {exc.stderr.strip()}"
        ) from exc

    if not key:
        raise RuntimeError(
            f"Seahorse returned empty secret for application={application}, credential={credential}."
        )
    return key


class MassiveClient:
    """Thread-safe REST client for Massive US equity market & fundamental endpoints."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = MASSIVE_BASE_URL,
        timeout: float = 30.0,
        max_retries: int = 5,
        pool_maxsize: int = 32,
        seahorse_application: str = "eigentilt",
        seahorse_credential: str = "massive-api-key",
    ) -> None:
        self.api_key = api_key or load_massive_api_key(
            application=seahorse_application,
            credential=seahorse_credential,
        )
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self._pool_maxsize = pool_maxsize
        self._local = threading.local()

    def _session(self) -> requests.Session:
        sess = getattr(self._local, "session", None)
        if sess is None:
            sess = requests.Session()
            adapter = HTTPAdapter(
                pool_connections=self._pool_maxsize,
                pool_maxsize=self._pool_maxsize,
            )
            sess.mount("https://", adapter)
            sess.mount("http://", adapter)
            sess.headers.update(
                {
                    "Authorization": f"Bearer {self.api_key}",
                    "Accept": "application/json",
                }
            )
            self._local.session = sess
        return sess

    def _get_json(self, url: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """Execute GET with exponential backoff on 429, 5xx, and transient network errors."""
        sess = self._session()
        backoff = 0.5
        last_exc: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                resp = sess.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 404:
                    return {"results": [], "status": "NOT_FOUND"}
                if resp.status_code in (429, 500, 502, 503, 504):
                    retry_after = resp.headers.get("Retry-After")
                    sleep_s = float(retry_after) if retry_after and retry_after.isdigit() else backoff
                    logger.debug(
                        "Massive HTTP %s on %s (attempt %d/%d); sleeping %.1fs",
                        resp.status_code,
                        url,
                        attempt,
                        self.max_retries,
                        sleep_s,
                    )
                    time.sleep(min(sleep_s, 30.0))
                    backoff = min(backoff * 2.0, 20.0)
                    continue
                resp.raise_for_status()
            except (requests.RequestException, ValueError) as exc:
                last_exc = exc
                if attempt == self.max_retries:
                    break
                time.sleep(min(backoff, 20.0))
                backoff = min(backoff * 2.0, 20.0)

        raise RuntimeError(f"Massive request failed after {self.max_retries} attempts for {url}: {last_exc}")

    def _paginate(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        max_pages: int | None = 2000,
    ) -> list[dict[str, Any]]:
        """Follow Massive cursor pagination (`next_url`) until exhausted."""
        url: str | None = f"{self.base_url}{path}"
        cur_params: dict[str, Any] | None = dict(params or {})
        out: list[dict[str, Any]] = []
        seen_urls: set[str] = set()
        pages = 0

        while url:
            if url in seen_urls and cur_params is None:
                logger.warning("Repeated next_url detected on %s; stopping pagination to avoid loop.", path)
                break
            seen_urls.add(url)

            payload = self._get_json(url, params=cur_params)
            results = payload.get("results")
            if isinstance(results, list):
                out.extend(results)
            elif isinstance(results, dict):
                out.append(results)
            pages += 1
            if max_pages is not None and pages >= max_pages:
                logger.warning("Reached max_pages=%d on %s (%d rows).", max_pages, path, len(out))
                break
            next_url = payload.get("next_url")
            if next_url:
                url = str(next_url)
                cur_params = None  # next_url already carries query params
            else:
                url = None

        return out

    # ------------------------------------------------------------------
    # Verified Massive Endpoints
    # ------------------------------------------------------------------

    def get_grouped_daily(self, trade_date: date) -> list[dict[str, Any]]:
        """Fetch all US stocks OHLCV for a single trading day (split-adjusted only)."""
        path = f"/v2/aggs/grouped/locale/us/market/stocks/{trade_date.isoformat()}"
        payload = self._get_json(
            f"{self.base_url}{path}",
            params={"adjusted": "true", "include_otc": "false"},
        )
        results = payload.get("results")
        return results if isinstance(results, list) else []

    def get_reference_tickers(
        self,
        active: bool = True,
        ticker_types: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch US stock reference directory (CIK, exchange, type, FIGI)."""
        if ticker_types:
            rows: list[dict[str, Any]] = []
            for ttype in ticker_types:
                rows.extend(
                    self._paginate(
                        "/v3/reference/tickers",
                        params={
                            "market": "stocks",
                            "locale": "us",
                            "active": "true" if active else "false",
                            "type": ttype,
                            "limit": 1000,
                        },
                    )
                )
            return rows

        return self._paginate(
            "/v3/reference/tickers",
            params={
                "market": "stocks",
                "locale": "us",
                "active": "true" if active else "false",
                "limit": 1000,
            },
        )

    def get_ticker_detail(self, ticker: str, as_of_date: date | str | None = None) -> dict[str, Any] | None:
        """Fetch detailed ticker reference (SIC code, market cap, shares, list_date).

        Optionally passes `date=YYYY-MM-DD` to query historical point-in-time reference details.
        """
        params: dict[str, Any] | None = None
        if as_of_date is not None:
            dt_str = as_of_date.isoformat() if isinstance(as_of_date, date) else str(as_of_date)
            params = {"date": dt_str}
        payload = self._get_json(f"{self.base_url}/v3/reference/tickers/{ticker}", params=params)
        res = payload.get("results")
        return res if isinstance(res, dict) else None

    def get_dividends(self, start_date: date, end_date: date) -> list[dict[str, Any]]:
        """Fetch cash dividends (cash_amount is UNADJUSTED; requires forward split adjustment)."""
        return self._paginate(
            "/v3/reference/dividends",
            params={
                "ex_dividend_date.gte": start_date.isoformat(),
                "ex_dividend_date.lte": end_date.isoformat(),
                "limit": 1000,
                "order": "asc",
                "sort": "ex_dividend_date",
            },
        )

    def get_splits(self, start_date: date, end_date: date) -> list[dict[str, Any]]:
        """Fetch stock splits executed between start_date and end_date."""
        return self._paginate(
            "/v3/reference/splits",
            params={
                "execution_date.gte": start_date.isoformat(),
                "execution_date.lte": end_date.isoformat(),
                "limit": 1000,
                "order": "asc",
                "sort": "execution_date",
            },
        )

    def get_ratios(self) -> list[dict[str, Any]]:
        """Fetch latest financial ratios snapshot across US stocks."""
        return self._paginate(
            "/stocks/financials/v1/ratios",
            params={"limit": 1000},
        )

    def get_balance_sheets(
        self,
        start_filing_date: date,
        end_filing_date: date,
        timeframe: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch PIT balance sheets filtered by SEC filing_date."""
        params: dict[str, Any] = {
            "filing_date.gte": start_filing_date.isoformat(),
            "filing_date.lte": end_filing_date.isoformat(),
            "limit": 1000,
        }
        if timeframe:
            params["timeframe"] = timeframe
        return self._paginate("/stocks/financials/v1/balance-sheets", params=params)

    def get_income_statements(
        self,
        start_filing_date: date,
        end_filing_date: date,
        timeframe: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch PIT income statements filtered by SEC filing_date."""
        params: dict[str, Any] = {
            "filing_date.gte": start_filing_date.isoformat(),
            "filing_date.lte": end_filing_date.isoformat(),
            "limit": 1000,
        }
        if timeframe:
            params["timeframe"] = timeframe
        return self._paginate("/stocks/financials/v1/income-statements", params=params)

    def get_short_interest(self, start_date: date, end_date: date) -> list[dict[str, Any]]:
        """Fetch FINRA bi-monthly short interest & days-to-cover."""
        return self._paginate(
            "/stocks/v1/short-interest",
            params={
                "settlement_date.gte": start_date.isoformat(),
                "settlement_date.lte": end_date.isoformat(),
                "limit": 1000,
            },
        )

    def get_treasury_yields(self, start_date: date, end_date: date) -> list[dict[str, Any]]:
        """Fetch daily US Treasury yield curve (used for daily risk-free rate)."""
        return self._paginate(
            "/fed/v1/treasury-yields",
            params={
                "date.gte": start_date.isoformat(),
                "date.lte": end_date.isoformat(),
                "limit": 1000,
            },
        )
