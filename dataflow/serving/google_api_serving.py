import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

from dataflow.core import LLMServingABC


_GOOGLE_API_URL = "https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze"


class PerspectiveAPIServing(LLMServingABC):
    """Score text using Google Perspective or a compatible comments:analyze URL."""

    def __init__(
        self,
        max_workers: int = 10,
        *,
        api_url: str | None = None,
        api_key: str | None = None,
    ):
        # Never forward ambient Google credentials to a custom endpoint.
        if api_url is None:
            api_url = _GOOGLE_API_URL
            api_key = api_key or os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("Set GOOGLE_API_KEY or pass api_key for Google Perspective.")

        self.api_url = api_url
        self.api_key = api_key
        self.max_workers = max_workers

    def _call_api(self, text: str) -> float:
        response = requests.post(
            self.api_url,
            params={"key": self.api_key},
            json={"comment": {"text": text}, "requestedAttributes": {"TOXICITY": {}}},
            timeout=30,
            allow_redirects=False,
        )
        response.raise_for_status()
        scores = response.json()["attributeScores"]["TOXICITY"]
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

        if scores and all(math.isnan(score) for score in scores):
            raise RuntimeError(
                "Perspective scoring failed for all inputs. Check the API URL, key and response format."
            )
        return scores

    def start_serving(self) -> None:
        """HTTP requests need no startup."""

    def cleanup(self) -> None:
        """No persistent connections to close."""
