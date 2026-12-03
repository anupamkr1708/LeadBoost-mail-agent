"""HTTP transport regressions for the read-only operator checker."""

import io
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from scripts import c95_alert_check as checker


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    requests = []
    responses = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            if not responses:
                self.send_error(404)
                return
            status, headers, body = responses.pop(0)
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05})
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests, responses
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.parametrize("status", [301, 302, 303, 307, 308])
def test_operator_get_stops_at_redirect(endpoint, status):
    base, requests, responses = endpoint
    responses.append((status, {"Location": "/moved"}, b""))
    with pytest.raises(checker.Refused, match="redirects are disabled"):
        checker._get_json(base + checker.DISPATCH_PATH, "fixture-key", timeout=5, retries=1, backoff=0)
    assert requests == [checker.DISPATCH_PATH]


def test_short_body_can_recover_on_retry(endpoint):
    base, requests, responses = endpoint
    responses.extend([(200, {"Content-Length": "12"}, b"{"), (200, {}, b'{"ok": true}')])
    result = checker._get_json(base + checker.WORKER_PATH, "fixture-key", timeout=5, retries=1, backoff=0)
    assert result == {"ok": True}
    assert requests == [checker.WORKER_PATH] * 2


def test_persistent_short_body_pages_and_notifies(endpoint, monkeypatch):
    base, requests, responses = endpoint
    responses.extend([(200, {"Content-Length": "12"}, b"{")] * 2)
    notifications = []
    monkeypatch.setattr(checker, "send_webhook", lambda url, text, timeout: notifications.append(text))
    out, err = io.StringIO(), io.StringIO()
    code = checker.run(
        ["--base-url", base, "--retries", "1", "--retry-backoff", "0", "--timeout", "5"],
        env={checker.KEY_ENV: "fixture-key", checker.WEBHOOK_ENV: "https://example.invalid/alerts"},
        out=out, err=err,
    )
    assert requests == [checker.DISPATCH_PATH] * 2
    assert code == checker.PAGE
    assert "[PAGE] endpoint_unreadable" in out.getvalue()
    assert "after 2 attempts (IncompleteRead)" in out.getvalue()
    assert notifications == [out.getvalue().rstrip("\n")]
    assert "fixture-key" not in out.getvalue() + err.getvalue()
