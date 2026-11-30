"""scripts/c95_alert_check.py -- the minimum-alerts checker (read-only, stdlib only).

The checker is fed with the output of the REAL operator endpoints (``/system/metrics/dispatch`` and
``/system/metrics/worker`` served by the real app over SQLite), so a change to the response shape breaks these
tests instead of silently blinding the alerts. The checker itself talks to a throw-away ``http.server`` on
127.0.0.1 that replays those snapshots. No hosted service, no database but SQLite, no mail.
"""

from __future__ import annotations

import ast
import importlib.util
import io
import itertools
import json
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from mailer_agent.models import ExternalDispatchState as S
from mailer_agent.models import WorkerRuntimeStatus
from tests.dispatch_support import seed_dispatch
from tests.pr4_support import NOW, OP_KEY, ago

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "c95_alert_check.py"
_spec = importlib.util.spec_from_file_location("c95_alert_check", SCRIPT)
ck = importlib.util.module_from_spec(_spec)
sys.modules["c95_alert_check"] = ck
_spec.loader.exec_module(ck)

_seq = itertools.count(1)


# ------------------------------------------------------------------ helpers
def _seed(env, state, *, created=None, claimed_at=None, message=True):
    with env.sm() as s:
        d = seed_dispatch(s, state=state.value, mailbox=False, claimed_at=claimed_at,
                          claimed_by="w" if claimed_at is not None else None,
                          email=f"lead{next(_seq)}@example.com")
        if not message:
            d.message_id = None
        if created is not None:
            d.created_at = created
        s.commit()


def _heartbeat(env, *, age=10, stopped=False, role="worker", n=None):
    with env.sm() as s:
        s.add(WorkerRuntimeStatus(
            instance_id=f"{next(_seq):032x}" if n is None else f"{n:032x}", role=role,
            started_at=ago(3600), heartbeat_at=ago(age), stopped_at=ago(1) if stopped else None,
        ))
        s.commit()


def _snapshots(env):
    """What the REAL app returns right now for the two endpoints the checker reads."""
    return {p: env.get(p).json() for p in (ck.DISPATCH_PATH, ck.WORKER_PATH)}


class _Replay:
    """A 127.0.0.1 server replaying fixed bodies; verifies the operator header like the real dependency does."""

    def __init__(self, routes, key=OP_KEY):
        replay = self
        self.routes, self.key, self.seen = routes, key, []

        class H(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                replay.seen.append((self.command, self.path, self.headers.get(ck.HEADER)))
                if self.headers.get(ck.HEADER) != replay.key:
                    return self._send(401, b'{"detail":"Invalid or missing operator key"}')
                status, body = replay.routes.get(self.path, (404, b'{"detail":"Not Found"}'))
                self._send(status, body if isinstance(body, bytes) else json.dumps(body).encode())

            def _send(self, code, body):
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):  # silence
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture()
def serve():
    started = []

    def _serve(routes, key=OP_KEY):
        r = _Replay(routes, key)
        started.append(r)
        return r

    yield _serve
    for r in started:
        r.close()


def _routes(env):
    return {p: (200, body) for p, body in _snapshots(env).items()}


def _run(url, extra=(), env=None, now=1_000_000.0):
    out, err = io.StringIO(), io.StringIO()
    environ = {ck.KEY_ENV: OP_KEY} if env is None else env
    code = ck.run(["--base-url", url, "--retries", "0", "--retry-backoff", "0", "--timeout", "5", *extra],
                  env=environ, now_fn=lambda: now, out=out, err=err)
    return code, out.getvalue(), err.getvalue()


# ------------------------------------------------------------------ guards
@pytest.mark.parametrize("url", [
    "http://api.example.com", "http://localhost:8000", "ftp://api.example.com", "https://", "api.example.com",
    "https://user:pw@api.example.com", "https://api.example.com/?k=v", "https://api.example.com/#x", "",
    "http://127.0.0.1.evil.example", "http://[::1]:8000", "https://api.example.com:notaport",
])
def test_anything_but_https_or_loopback_127_is_refused(url):
    with pytest.raises(ck.Refused):
        ck.validate_base_url(url)


@pytest.mark.parametrize("url,expected", [
    ("https://api.example.com", "https://api.example.com"),
    ("https://api.example.com/", "https://api.example.com"),
    ("http://127.0.0.1:8123", "http://127.0.0.1:8123"),
])
def test_accepted_urls(url, expected):
    assert ck.validate_base_url(url) == expected


def test_refused_url_exits_3_and_makes_no_request():
    code, out, err = _run("http://example.com")
    assert code == ck.USAGE and out == "" and "REFUSED" in err


def test_missing_key_exits_3_and_never_contacts_the_server(serve, operator_env):
    srv = serve(_routes(operator_env))
    code, out, err = _run(srv.url, env={})
    assert code == ck.USAGE and "C95_OPERATOR_KEY" in err and srv.seen == []


def test_webhook_must_be_https(serve, operator_env):
    srv = serve(_routes(operator_env))
    code, _, err = _run(srv.url, env={ck.KEY_ENV: OP_KEY, ck.WEBHOOK_ENV: "http://hooks.example.com/x"})
    assert code == ck.USAGE and "https" in err and srv.seen == []


def test_threshold_order_is_validated():
    code, _, err = _run("http://127.0.0.1:1", ["--queue-warn-seconds", "900", "--queue-page-seconds", "300"])
    assert code == ck.USAGE


def test_script_is_stdlib_only_and_get_only():
    tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            mods.add((n.module or "").split(".")[0])
    mods.discard("__future__")
    assert mods <= set(sys.stdlib_module_names), mods - set(sys.stdlib_module_names)
    # the only non-GET request is the optional webhook notification
    posts = [n for n in ast.walk(tree) if isinstance(n, ast.keyword) and n.arg == "method"
             and isinstance(n.value, ast.Constant) and n.value.value != "GET"]
    assert [p.value.value for p in posts] == ["POST"]


# ------------------------------------------------------------------ evaluation on REAL endpoint output
def test_healthy_system_is_ok_and_reads_only_the_two_endpoints_with_get(serve, operator_env):
    _heartbeat(operator_env)
    srv = serve(_routes(operator_env))
    code, out, _ = _run(srv.url)
    assert code == 0 and "RESULT: OK" in out and "PAGE" not in out and "WARN" not in out
    assert srv.seen == [("GET", ck.DISPATCH_PATH, OP_KEY), ("GET", ck.WORKER_PATH, OP_KEY)]


def test_the_operator_key_never_appears_in_any_output(serve, operator_env):
    _seed(operator_env, S.UNKNOWN)
    srv = serve(_routes(operator_env))
    code, out, err = _run(srv.url, env={ck.KEY_ENV: OP_KEY})
    assert code == 2 and OP_KEY not in out + err
    wrong = serve(_routes(operator_env), key="the-right-key")
    code, out, err = _run(wrong.url)  # 401 path
    assert code == 3 and OP_KEY not in out + err


def test_unknown_outcome_pages(serve, operator_env):
    _heartbeat(operator_env)
    _seed(operator_env, S.UNKNOWN)
    code, out, _ = _run(serve(_routes(operator_env)).url)
    assert code == 2 and "[PAGE] unknown_outcomes: 1 dispatch" in out


def test_expired_lease_warns(serve, operator_env):
    _heartbeat(operator_env)
    _seed(operator_env, S.SENDING, claimed_at=ago(5000, naive=True))
    code, out, _ = _run(serve(_routes(operator_env)).url)
    assert code == 1 and "[WARN] stale_sending" in out


def test_a_live_unexpired_send_is_not_stale(serve, operator_env):
    _heartbeat(operator_env)
    _seed(operator_env, S.SENDING, claimed_at=ago(5, naive=True))
    code, out, _ = _run(serve(_routes(operator_env)).url)
    assert code == 0


@pytest.mark.parametrize("age,expected", [(299, 0), (300, 1), (899, 1), (900, 2)])
def test_ready_to_send_queue_age_thresholds(serve, operator_env, age, expected):
    _heartbeat(operator_env)
    _seed(operator_env, S.QUEUED, created=ago(age))
    code, out, _ = _run(serve(_routes(operator_env)).url)
    assert code == expected, out


def test_awaiting_generation_age_is_watched_separately(serve, operator_env):
    _heartbeat(operator_env)
    _seed(operator_env, S.QUEUED, created=ago(1000), message=False)
    code, out, _ = _run(serve(_routes(operator_env)).url)
    assert code == 2 and "queue_awaiting_generation" in out and "[OK  ] queue_ready_to_send" in out


def test_thresholds_are_adjustable(serve, operator_env):
    _heartbeat(operator_env)
    _seed(operator_env, S.QUEUED, created=ago(100))
    srv = serve(_routes(operator_env))
    assert _run(srv.url)[0] == 0
    assert _run(srv.url, ["--queue-warn-seconds", "60", "--queue-page-seconds", "600"])[0] == 1


def test_held_and_cancelled_drafts_are_counted_as_unrecognized_and_never_alert(serve, operator_env):
    """Pins the documented limit: the dispatch endpoint lumps held (`awaiting_approval`) and `cancelled` rows into
    `unrecognized_state_rows`. If a future change gives them their own counters this test says so, and the checker
    (and docs/OPERATOR_ALERTS.md) should then evaluate a held-draft age instead."""
    _heartbeat(operator_env)
    for st in (S.AWAITING_APPROVAL, S.AWAITING_APPROVAL, S.CANCELLED):
        _seed(operator_env, st)
    snap = _snapshots(operator_env)
    assert snap[ck.DISPATCH_PATH]["unrecognized_state_rows"] == 3
    assert "awaiting_approval" not in snap[ck.DISPATCH_PATH]["states"]
    code, out, _ = _run(serve({p: (200, b) for p, b in snap.items()}).url)
    assert code == 0 and "NOT alertable" in out


# ---- worker
def test_no_heartbeat_ever_pages(serve, operator_env):
    code, out, _ = _run(serve(_routes(operator_env)).url)
    assert code == 2 and "no scheduler process has ever recorded" in out


def test_stale_heartbeat_pages(serve, operator_env):
    _heartbeat(operator_env, age=121)
    code, out, _ = _run(serve(_routes(operator_env)).url)
    assert code == 2 and "stale" in out


def test_heartbeat_exactly_at_the_threshold_is_still_fresh(serve, operator_env):
    _heartbeat(operator_env, age=120)
    assert _run(serve(_routes(operator_env)).url)[0] == 0


def test_graceful_stop_pages(serve, operator_env):
    _heartbeat(operator_env, stopped=True)
    code, out, _ = _run(serve(_routes(operator_env)).url)
    assert code == 2 and "graceful stop" in out


def test_two_fresh_processes_warn(serve, operator_env):
    _heartbeat(operator_env)
    _heartbeat(operator_env)
    code, out, _ = _run(serve(_routes(operator_env)).url)
    assert code == 1 and "2 fresh scheduler processes" in out


def test_one_fresh_plus_an_old_dead_row_is_ok(serve, operator_env):
    _heartbeat(operator_env)
    _heartbeat(operator_env, age=5000)
    assert _run(serve(_routes(operator_env)).url)[0] == 0


# ---- failed-dispatch delta
def test_failed_rate_is_not_evaluated_without_a_state_file(serve, operator_env):
    _heartbeat(operator_env)
    for _ in range(9):
        _seed(operator_env, S.FAILED)
    code, out, _ = _run(serve(_routes(operator_env)).url)
    assert code == 0 and "not evaluated" in out


def test_failed_delta_between_two_runs(serve, operator_env, tmp_path):
    _heartbeat(operator_env)
    state = str(tmp_path / "state.json")
    _seed(operator_env, S.FAILED)
    code, out, _ = _run(serve(_routes(operator_env)).url, ["--state-file", state], now=1000.0)
    assert code == 0 and "first sample recorded" in out
    for _ in range(4):
        _seed(operator_env, S.FAILED)
    code, out, _ = _run(serve(_routes(operator_env)).url, ["--state-file", state], now=1600.0)
    assert code == 0 and "4 new failed dispatch(es) in 10 min" in out
    for _ in range(5):
        _seed(operator_env, S.FAILED)
    code, out, _ = _run(serve(_routes(operator_env)).url, ["--state-file", state], now=2200.0)
    assert code == 1 and "[WARN] dispatch_failed_rate: 5 new" in out
    assert json.loads(Path(state).read_text())["failed"] == 10


def test_a_corrupt_state_file_is_treated_as_a_first_sample(serve, operator_env, tmp_path):
    _heartbeat(operator_env)
    state = tmp_path / "state.json"
    state.write_text("{not json")
    code, out, _ = _run(serve(_routes(operator_env)).url, ["--state-file", str(state)])
    assert code == 0 and "first sample" in out


def test_an_unwritable_state_file_warns_instead_of_hiding_the_result(serve, operator_env, tmp_path):
    _heartbeat(operator_env)
    code, out, _ = _run(serve(_routes(operator_env)).url, ["--state-file", str(tmp_path / "nodir" / "s.json")])
    assert code == 1 and "not writable" in out


# ------------------------------------------------------------------ failures of the read itself
@pytest.mark.parametrize("status,expected", [(401, 3), (403, 3), (404, 3), (503, 3), (500, 2)])
def test_http_errors_map_to_usage_or_blind(serve, operator_env, status, expected):
    routes = _routes(operator_env)
    routes[ck.DISPATCH_PATH] = (status, b'{"detail":"x"}')
    code, out, err = _run(serve(routes).url)
    assert code == expected
    if expected == 2:
        assert "[PAGE] endpoint_unreadable" in out


def test_worker_endpoint_missing_is_reported_by_path(serve, operator_env):
    routes = _routes(operator_env)
    del routes[ck.WORKER_PATH]
    code, _, err = _run(serve(routes).url)
    assert code == 3 and ck.WORKER_PATH in err and "404" in err


def test_unreachable_server_pages_after_retries(operator_env):
    code, out, _ = _run("http://127.0.0.1:9")
    assert code == 2 and "endpoint_unreadable" in out


def test_invalid_json_pages(serve, operator_env):
    routes = _routes(operator_env)
    routes[ck.DISPATCH_PATH] = (200, b"<html>not json</html>")
    assert _run(serve(routes).url)[0] == 2


def test_schema_drift_is_a_refusal_not_a_silent_pass(serve, operator_env):
    routes = _routes(operator_env)
    del routes[ck.DISPATCH_PATH][1]["states"]["unknown"]
    code, _, err = _run(serve(routes).url)
    assert code == 3 and "states.unknown" in err
    routes = _routes(operator_env)
    routes[ck.WORKER_PATH][1]["summary"]["fresh"] = "1"
    assert _run(serve(routes).url)[0] == 3


# ------------------------------------------------------------------ webhook
def test_webhook_is_called_only_when_not_ok_and_never_carries_the_key(serve, operator_env, monkeypatch):
    sent = []
    monkeypatch.setattr(ck, "send_webhook", lambda url, text, timeout: sent.append((url, text)))
    env = {ck.KEY_ENV: OP_KEY, ck.WEBHOOK_ENV: "https://hooks.example.com/T/x"}
    _heartbeat(operator_env)
    assert _run(serve(_routes(operator_env)).url, env=env)[0] == 0 and sent == []
    _seed(operator_env, S.UNKNOWN)
    code, _, _ = _run(serve(_routes(operator_env)).url, env=env)
    assert code == 2 and len(sent) == 1 and "RESULT: PAGE" in sent[0][1] and OP_KEY not in sent[0][1]


def test_webhook_failure_does_not_change_the_exit_code_or_leak_the_url(serve, operator_env, monkeypatch):
    monkeypatch.setattr(ck, "send_webhook", lambda url, text, timeout: "URLError")
    _seed(operator_env, S.UNKNOWN)
    env = {ck.KEY_ENV: OP_KEY, ck.WEBHOOK_ENV: "https://hooks.example.com/secret-path"}
    code, out, err = _run(serve(_routes(operator_env)).url, env=env)
    assert code == 2 and "URLError" in err and "secret-path" not in out + err


def test_send_webhook_posts_json_text(monkeypatch):
    captured = {}

    class R:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout):
        captured.update(method=req.get_method(), data=req.data, ctype=req.get_header("Content-type"))
        return R()

    monkeypatch.setattr(ck.urllib.request, "urlopen", fake_urlopen)
    assert ck.send_webhook("https://hooks.example.com/x", "hello", 5) is None
    assert captured["method"] == "POST" and json.loads(captured["data"]) == {"text": "hello"}
    monkeypatch.setattr(ck.urllib.request, "urlopen", lambda *a, **k: (_ for _ in ()).throw(OSError("boom")))
    assert ck.send_webhook("https://hooks.example.com/x", "hello", 5) == "OSError"


# ------------------------------------------------------------------ the real command line
def test_command_line_exit_codes_end_to_end(serve, operator_env):
    _heartbeat(operator_env)
    srv = serve(_routes(operator_env))
    base = [sys.executable, str(SCRIPT), "--base-url", srv.url, "--retries", "0"]
    env = {"C95_OPERATOR_KEY": OP_KEY, "PATH": ""}
    p = subprocess.run(base, env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "RESULT: OK" in p.stdout and OP_KEY not in p.stdout + p.stderr
    p = subprocess.run(base, env={"PATH": ""}, capture_output=True, text=True, timeout=60)
    assert p.returncode == 3
    p = subprocess.run([sys.executable, str(SCRIPT), "--base-url", "http://example.com"], env=env,
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 3
