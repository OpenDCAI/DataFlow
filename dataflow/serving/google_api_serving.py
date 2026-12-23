import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock
from time import monotonic, sleep

import requests
from tqdm import tqdm
from urllib3.exceptions import InvalidHeader
from urllib3.util import Retry

from dataflow import get_logger
from dataflow.core import LLMServingABC


_GOOGLE_API_URL = "https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze"
_MAX_RETRIES = 2


class PerspectiveAPIServing(LLMServingABC):
    """Score text using Google Perspective or a compatible comments:analyze URL."""

    def __init__(
        self,
        max_workers: int = 10,
        *,
        api_url: str | None = None,
        api_key: str | None = None,
        requests_per_second: float | None = None,
    ):
        # Never forward ambient Google credentials to a custom endpoint.
        if api_url is None:
            api_url = _GOOGLE_API_URL
            api_key = api_key or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("Set GOOGLE_API_KEY or pass api_key for Google Perspective.")

        if requests_per_second is not None and not (0 < requests_per_second < math.inf):
            raise ValueError("requests_per_second must be positive and finite.")

        self.api_url = api_url
        self.api_key = api_key
        self.max_workers = max_workers
        self._interval = 0 if requests_per_second is None else 1 / requests_per_second
        self._next_request = 0.0
        self._lock = Lock()

    def _wait_for_slot(self) -> None:
        # A 429 can extend the wait for all workers while they sleep.
        while True:
            with self._lock:
                now = monotonic()
                delay = self._next_request - now
                if delay <= 0:
                    self._next_request = now + self._interval
                    return
            sleep(delay)

    def _call_api(self, text: str) -> float:
        for attempt in range(_MAX_RETRIES + 1):
            self._wait_for_slot()
            response = requests.post(
                self.api_url,
                params={"key": self.api_key},
                json={"comment": {"text": text}, "requestedAttributes": {"TOXICITY": {}}},
                timeout=30,
                allow_redirects=False,
            )
            if response.status_code != 429 or attempt == _MAX_RETRIES:
                break

            try:
                retry_after = Retry().parse_retry_after(response.headers.get("Retry-After", "0"))
            except InvalidHeader:
                retry_after = 0
            if retry_after > 30:
                break
            delay = max(retry_after, 2**attempt)
            with self._lock:
                self._next_request = max(self._next_request, monotonic() + delay)

        response.raise_for_status()
        scores = response.json()["attributeScores"]["TOXICITY"]
        if not isinstance(scores, dict):
            raise ValueError("Invalid TOXICITY response.")
        # Preserve the original first-span score when the service provides spans.
        spans = scores.get("spanScores")
        score = spans[0]["score"] if spans else scores["summaryScore"]
        return float(score["value"])

    def generate_from_input(self, user_inputs: list[str]) -> list[float]:  # type: ignore
        """Return scores in input order, keeping NaN for individual failures."""
        scores = [math.nan] * len(user_inputs)
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self._call_api, text): i for i, text in enumerate(user_inputs)}
            for future in tqdm(as_completed(futures), total=len(futures), desc="Scoring"):
                try:
                    scores[futures[future]] = future.result()
                except (requests.RequestException, KeyError, TypeError, ValueError):
                    continue

        failed = sum(map(math.isnan, scores))
        if scores and failed == len(scores):
            raise RuntimeError(
                "Perspective scoring failed for all inputs. Check the API URL, key, rate limits and response format."
            )
        if failed:
            get_logger().warning(
                f"Perspective scoring failed for {failed}/{len(scores)} inputs. Returning NaN for these rows."
            )
        return scores

    def start_serving(self) -> None:
        """HTTP requests need no startup."""

    def cleanup(self) -> None:
        """No persistent connections to close."""
