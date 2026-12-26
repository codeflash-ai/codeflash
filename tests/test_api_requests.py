from __future__ import annotations

import json
from functools import partial
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import requests

from codeflash.api import aiservice, cfapi
from codeflash.languages import Language, set_current_language
from codeflash.models.ExperimentMetadata import ExperimentMetadata
from codeflash.models.models import OptimizedCandidateSource
from codeflash.version import __version__

if TYPE_CHECKING:
    from collections.abc import Iterator


def response(status: int, body: str) -> requests.Response:
    result = requests.Response()
    result.status_code = status
    result._content = body.encode("utf-8")
    return result


@pytest.fixture
def send(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    # Capture prepared requests after auth, JSON serialization and query encoding.
    transport = Mock()
    monkeypatch.setattr(requests.Session, "send", transport)
    monkeypatch.setattr(requests.sessions, "get_netrc_auth", lambda url: None)
    monkeypatch.setattr(cfapi, "get_codeflash_api_key", lambda: "default-key")
    monkeypatch.setenv("CODEFLASH_CFAPI_SERVER", "local")
    cfapi.get_cfapi_base_urls.cache_clear()
    cfapi.get_user_id.cache_clear()
    yield transport
    cfapi.get_cfapi_base_urls.cache_clear()
    cfapi.get_user_id.cache_clear()


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> aiservice.AiServiceClient:
    monkeypatch.setenv("CODEFLASH_AIS_SERVER", "local")
    monkeypatch.setattr(aiservice, "get_codeflash_api_key", lambda: "test-key")
    monkeypatch.setattr(aiservice, "get_repo_owner_and_name", lambda: ("owner", "project"))
    monkeypatch.setattr(aiservice, "get_last_commit_author_if_pr_exists", lambda repo: "author")
    monkeypatch.setattr(aiservice, "ph", Mock())
    return aiservice.AiServiceClient()


def test_optimize_keeps_valid_candidates_and_their_provenance(client: aiservice.AiServiceClient, send: Mock) -> None:
    code = "```python:maths.py\ndef double(n): return n * 2\n```"
    valid = {
        "source_code": code,
        "optimization_id": "opt-2",
        "explanation": "Multiply directly",
        "parent_id": "opt-1",
        "model": "test-model",
    }
    candidates = [{**valid, "source_code": "no code block"}, {"source_code": code}, valid]
    send.return_value = response(200, json.dumps({"optimizations": candidates}))

    (candidate,) = client.optimize_code(
        "def double(n): return n + n",
        "",
        "trace",
        experiment_metadata=ExperimentMetadata(id="experiment", group="control"),
        language_version="3.12",
        module_system="esm",
        n_candidates=3,
    )

    request = send.call_args.args[0]
    assert request.method == "POST"
    assert request.url == "http://localhost:8000/ai/optimize"
    assert request.headers["Authorization"] == "Bearer test-key"
    assert request.headers["Content-Type"] == "application/json"
    assert send.call_args.kwargs["timeout"] == client.timeout
    payload = json.loads(request.body)
    assert payload["experiment_metadata"] == {"id": "experiment", "group": "control"}
    assert payload["language_version"] == "3.12"
    assert "module_system" not in payload
    assert payload["n_candidates"] == 3
    assert candidate.source_code.file_to_path() == {"maths.py": "def double(n): return n * 2"}
    assert candidate.source == OptimizedCandidateSource.OPTIMIZE
    assert candidate.optimization_id == "opt-2"
    assert candidate.parent_id == "opt-1"
    assert candidate.model == "test-model"


def test_optimization_after_timeout_uses_next_sequence(client: aiservice.AiServiceClient, send: Mock) -> None:
    set_current_language(Language.TYPESCRIPT)
    result = {
        "source_code": "```typescript:maths.ts\nexport const double = (n: number) => n * 2;\n```",
        "optimization_id": "opt-3",
        "explanation": "Multiply directly",
    }
    send.side_effect = [requests.Timeout("timed out"), response(200, json.dumps({"optimizations": [result]}))]
    source = "export const double = (n: number) => n + n;"
    optimize = partial(
        client.optimize_code, source, "", language="typescript", language_version="ES2022", module_system="esm"
    )
    assert optimize("first") == []
    (candidate,) = optimize("second")
    assert candidate.optimization_id == "opt-3"

    first, second = [json.loads(call.args[0].body) for call in send.call_args_list]
    assert (first["call_sequence"], second["call_sequence"]) == (1, 2)
    assert second["trace_id"] == "second"
    assert second["module_system"] == "esm"


def test_empty_profile_skips_request_without_consuming_a_sequence(client: aiservice.AiServiceClient, send: Mock) -> None:
    source = "def double(n): return n + n"
    assert client.optimize_python_code_line_profiler(source, "", "trace", "", 1) == []
    send.assert_not_called()

    send.return_value = response(200, '{"optimizations": []}')
    assert client.optimize_python_code_line_profiler(source, "", "trace", "line 1: 42 ns", 1) == []
    request = send.call_args.args[0]
    assert request.url == "http://localhost:8000/ai/optimize-line-profiler"
    payload = json.loads(request.body)
    assert payload["call_sequence"] == 1
    assert payload["line_profiler_results"] == "line 1: 42 ns"


@pytest.mark.parametrize("body", ['{"error":"overloaded"}', "overloaded"])
def test_optimization_reports_http_error(
    client: aiservice.AiServiceClient, send: Mock, caplog: pytest.LogCaptureFixture, body: str
) -> None:
    send.return_value = response(503, body)
    assert client.optimize_code("x = 1", "", "trace", language_version="3.12") == []
    assert "503 - overloaded" in caplog.text


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("legacy-user", "legacy-user"),
        (json.dumps({"userId": "user", "min_version": __version__}), "user"),
        ('{"userId":"user","min_version":"999.0.0"}', None),
        ('{"min_version":"0.0.1"}', None),
    ],
)
def test_user_lookup_checks_cli_version(send: Mock, body: str, expected: str | None) -> None:
    send.return_value = response(200, body)
    assert cfapi.get_user_id(api_key="explicit-key", suppress_errors=True) == expected
    request = send.call_args.args[0]
    assert request.method == "GET"
    assert request.url == "http://localhost:3001/cfapi/cli-get-user"
    assert request.headers["Authorization"] == "Bearer explicit-key"
    assert request.headers["cli_version"] == __version__


@pytest.mark.parametrize("body", ['{"error":"not found"}', '{"message":"not found"}', "not found"])
def test_cfapi_error_preserves_response_and_respects_suppression(
    send: Mock, caplog: pytest.LogCaptureFixture, body: str
) -> None:
    send.return_value = response(404, body)
    assert cfapi.make_cfapi_request("/lookup", "GET", suppress_errors=True) is send.return_value
    assert "not found" not in caplog.text
    assert cfapi.make_cfapi_request("/lookup", "GET", params={"name": "a+b"}) is send.return_value
    assert "not found" in caplog.text
    assert send.call_args.args[0].url == "http://localhost:3001/cfapi/lookup?name=a%2Bb"


@pytest.mark.parametrize(
    ("status", "body", "expected"),
    [
        (200, '{"src/math.py":["double()", "double", "triple()"]}', {"math.py": {"double", "triple"}}),
        (200, '{"error":"no existing optimizations"}', {}),
        (404, '{"error":"not found"}', {}),
        (503, "unavailable", {}),
        (200, "bad response", {}),
    ],
)
def test_blocklist_normalizes_results_and_fails_open(
    monkeypatch: pytest.MonkeyPatch, send: Mock, status: int, body: str, expected: dict[str, set[str]]
) -> None:
    monkeypatch.setattr(cfapi, "get_pr_number", lambda: 42)
    monkeypatch.setattr(cfapi, "get_repo_owner_and_name", lambda: ("owner", "project"))
    monkeypatch.setattr(cfapi, "sentry_sdk", Mock())
    send.return_value = response(status, body)

    assert cfapi.get_blocklisted_functions() == expected
    request = send.call_args.args[0]
    assert request.method == "POST"
    assert request.url == "http://localhost:3001/cfapi/verify-existing-optimizations"
    assert request.headers["Authorization"] == "Bearer default-key"
    assert json.loads(request.body) == {"pr_number": 42, "repo_owner": "owner", "repo_name": "project"}
