"""Exercise the Worker's optional checks offline, without Cloudflare credentials."""

import asyncio
import json
import sys
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


class ConversionError(Exception):
    """Stand-in for an error converting a JavaScript value to Python."""


class JsException(Exception):
    """Stand-in for an exception raised in JavaScript."""


@pytest.fixture
def worker(monkeypatch):
    # Only replace the runtime boundary. Load the same entrypoint Wrangler runs.
    class Entrypoint:
        async def fetch(self, request):
            return request

    ffi = SimpleNamespace(
        ConversionError=ConversionError,
        JsException=JsException,
        create_proxy=None,
        run_sync=None,
        to_js=None,
    )
    sdk = SimpleNamespace(
        asgi=SimpleNamespace(entrypoint=lambda app: Entrypoint),
        wait_until=None,
        fetch=AsyncMock(),
    )
    monkeypatch.setitem(sys.modules, "pyodide.ffi", ffi)
    monkeypatch.setitem(sys.modules, "workers", sdk)
    path = Path(__file__).resolve().parents[1] / "worker/src/worker.py"
    return SimpleNamespace(**run_path(str(path)), sdk=sdk)


def verify(worker, secret="test-secret", token="test-token"):
    env = SimpleNamespace(TURNSTILE_SECRET=secret)
    return asyncio.run(worker._siteverify(env, token, "192.0.2.1"))


def test_no_request_without_both_a_secret_and_a_token(worker):
    assert verify(worker, secret=None) == "none"
    assert verify(worker, token="") == "none"
    worker.sdk.fetch.assert_not_called()


@pytest.mark.parametrize(
    ("http_ok", "body", "expected"),
    [
        (True, {"success": True}, "ok"),
        (True, {"success": False}, "fail"),
        (False, {"success": True}, "err"),
        (True, {"success": "false"}, "err"),
        (True, {"success": 1}, "err"),
        (True, {}, "err"),
        (True, [], "err"),
    ],
)
def test_verification_requires_a_boolean_on_a_successful_response(
    worker, http_ok, body, expected
):
    worker.sdk.fetch.return_value = SimpleNamespace(
        ok=http_ok, json=AsyncMock(return_value=body)
    )
    assert verify(worker) == expected


def test_verification_errors_do_not_expose_request_data(worker, caplog):
    worker.sdk.fetch.side_effect = OSError("test-secret test-token 192.0.2.1")
    assert verify(worker) == "err"
    worker.sdk.fetch.side_effect = None
    worker.sdk.fetch.return_value = SimpleNamespace(
        ok=True, json=AsyncMock(side_effect=json.JSONDecodeError("invalid", "", 0))
    )
    assert verify(worker) == "err"
    assert "Turnstile" in caplog.text
    assert all(
        value not in caplog.text for value in ("test-secret", "test-token", "192.0.2.1")
    )


def test_unexpected_verification_errors_propagate(worker):
    worker.sdk.fetch.side_effect = RuntimeError("unexpected")
    with pytest.raises(RuntimeError, match="unexpected"):
        verify(worker)


@pytest.mark.parametrize("error", [JsException, ConversionError])
def test_missing_or_unreadable_metadata_does_not_block_requests(worker, caplog, error):
    request = SimpleNamespace(headers={"cf-ray": "ray", "cf-ipcountry": "CO"})
    entrypoint = worker.Default()
    assert asyncio.run(entrypoint.fetch(request)) is request
    request.cf = SimpleNamespace(to_py=Mock(side_effect=error("private metadata")))
    assert asyncio.run(entrypoint.fetch(request)) is request
    assert worker._visitor(request)["co"] == "CO"
    assert "metadata" in caplog.text
    assert "private metadata" not in caplog.text


def test_metadata_is_used_once_for_the_matching_request(worker):
    request = SimpleNamespace(
        headers={"cf-ray": "ray"}, cf=SimpleNamespace(to_py=lambda: {"country": "CO"})
    )
    asyncio.run(worker.Default().fetch(request))
    assert worker._visitor(request)["co"] == "CO"
    assert worker._visitor(request)["co"] == ""
