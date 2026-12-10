import json
import math
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import parse_qs

import pandas as pd
import pytest
import requests

from dataflow.utils import registry


pytestmark = pytest.mark.cpu
DATAFLOW = Path(__file__).resolve().parents[2] / "dataflow"
CUSTOM_URL = "https://moderation.example/v1alpha1/comments:analyze"
GOOGLE_URL = "https://commentanalyzer.googleapis.com/v1alpha1/comments:analyze"

# Load the real adapter without importing unrelated GPU backends in dataflow.serving.
PerspectiveAPIServing = runpy.run_path(str(DATAFLOW / "serving/google_api_serving.py"))["PerspectiveAPIServing"]


@pytest.fixture
def filter_cls(monkeypatch):
    operators = DATAFLOW / "operators/general_text"
    monkeypatch.setattr(registry, "OPERATOR_REGISTRY", registry.Registry("operators"))
    serving = SimpleNamespace(PerspectiveAPIServing=PerspectiveAPIServing)
    monkeypatch.setitem(sys.modules, "dataflow.serving", serving)
    evaluator = runpy.run_path(str(operators / "eval/perspective_sample_evaluator.py"))
    general_text = SimpleNamespace(PerspectiveSampleEvaluator=evaluator["PerspectiveSampleEvaluator"])
    monkeypatch.setitem(sys.modules, "dataflow.operators.general_text", general_text)
    return runpy.run_path(str(operators / "filter/perspective_filter.py"))["PerspectiveFilter"]


@pytest.fixture
def send(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "google-only")
    with patch.object(requests.Session, "send") as send:
        send.return_value.json.return_value = {
            "attributeScores": {"TOXICITY": {"summaryScore": {"value": 0.8}}}
        }
        yield send


@pytest.mark.parametrize(
    "kwargs, url, expected_key",
    [
        ({}, GOOGLE_URL, "google-only"),
        ({"api_key": "explicit"}, GOOGLE_URL, "explicit"),
        ({"api_url": CUSTOM_URL, "api_key": "custom"}, CUSTOM_URL, "custom"),
        ({"api_url": CUSTOM_URL}, CUSTOM_URL, None),
    ],
)
def test_scoring_request_uses_only_the_configured_endpoint_and_key(send, kwargs, url, expected_key):
    serving = PerspectiveAPIServing(2, **kwargs)
    assert serving.start_serving() is None
    assert serving.generate_from_input(["hello"]) == [0.8]
    assert serving.cleanup() is None

    send.assert_called_once()
    request = send.call_args.args[0]
    assert request.method == "POST"
    target, _, query = request.url.partition("?")
    assert target == url
    assert parse_qs(query) == ({"key": [expected_key]} if expected_key else {})
    assert json.loads(request.body) == {"comment": {"text": "hello"}, "requestedAttributes": {"TOXICITY": {}}}
    assert send.call_args.kwargs["allow_redirects"] is False


def test_default_filter_requires_google_credentials(filter_cls, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        filter_cls()


def test_first_span_takes_precedence_over_summary(send):
    send.return_value.json.return_value["attributeScores"]["TOXICITY"]["spanScores"] = [
        {"score": {"value": 0.1}}, {"score": {"value": 0.9}}
    ]
    assert PerspectiveAPIServing().generate_from_input(["hello"]) == [0.1]


def test_injected_service_filters_in_order_and_keeps_failed_rows(filter_cls, send, monkeypatch):
    monkeypatch.delenv("GOOGLE_API_KEY")
    serving = PerspectiveAPIServing(api_url=CUSTOM_URL, max_workers=1)
    low = Mock()
    low.json.return_value = {"attributeScores": {"TOXICITY": {"summaryScore": {"value": 0.2}}}}
    send.side_effect = [low, requests.Timeout(), send.return_value]
    storage = Mock()
    storage.read.return_value = pd.DataFrame({"text": ["low", "failed", "high"]})

    operator = filter_cls(serving=serving)
    assert operator.run(storage, input_key="text") == ["PerspectiveScore"]
    result = storage.write.call_args.args[0]
    assert result["text"].tolist() == ["low", "failed"]
    assert result["PerspectiveScore"].iloc[0] == 0.2
    assert math.isnan(result["PerspectiveScore"].iloc[1])


def test_total_failure_stops_filter_before_writing(filter_cls, send):
    send.return_value.raise_for_status.side_effect = requests.HTTPError("404")
    storage = Mock()
    storage.read.return_value = pd.DataFrame({"text": ["one", "two"]})
    with pytest.raises(RuntimeError, match="all inputs"):
        filter_cls().run(storage, input_key="text")
    storage.write.assert_not_called()


def test_missing_scores_do_not_silently_pass_the_batch(send):
    send.return_value.json.return_value = {"attributeScores": {}}
    with pytest.raises(RuntimeError, match="all inputs"):
        PerspectiveAPIServing().generate_from_input(["hello"])


def test_empty_batch_makes_no_requests(send):
    assert PerspectiveAPIServing().generate_from_input([]) == []
    send.assert_not_called()
