#!/usr/bin/env python3
"""Minimum-alerts checker for the Mailer's operator endpoints (read-only, stdlib only).

It reads two operator-only endpoints and evaluates a handful of thresholds:

    GET /system/metrics/dispatch      (needs the PR-4 code)
    GET /system/metrics/worker        (needs the PR-4 code AND migration 010)

Usage (the operator key comes ONLY from the environment and is never printed or logged):

    export C95_OPERATOR_KEY=...                      # the value of SYSTEM_OPERATOR_API_KEY
    python scripts/c95_alert_check.py --base-url https://<api-host>
    python scripts/c95_alert_check.py --base-url https://<api-host> --state-file /path/state.json

Optional: C95_ALERT_WEBHOOK_URL (an https URL; receives {"text": "..."} when the result is WARN or PAGE).

Exit status: 0 = all OK | 1 = WARN | 2 = PAGE (including "the endpoint could not be read: we are blind")
             3 = the checker itself cannot run (bad arguments, missing key, 401/403/404/503, unexpected schema).

What this script does NOT do (see docs/OPERATOR_ALERTS.md): it sends no mail, writes nothing to the Mailer
(it only issues GET requests), connects to no database, and cannot see held drafts (`awaiting_approval`) or the
age of one: the dispatch endpoint does not report them (they are lumped into `unrecognized_state_rows`).
It refuses any URL that is not https:// (or exactly http://127.0.0.1, for tests).
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

OK, WARN, PAGE = 0, 1, 2
USAGE = 3
_LEVEL_NAME = {OK: "OK  ", WARN: "WARN", PAGE: "PAGE"}
KEY_ENV = "C95_OPERATOR_KEY"
WEBHOOK_ENV = "C95_ALERT_WEBHOOK_URL"
HEADER = "X-System-Operator-Key"
DISPATCH_PATH = "/system/metrics/dispatch"
WORKER_PATH = "/system/metrics/worker"


class Refused(Exception):
    """The checker will not run (exit 3)."""


class Blind(Exception):
    """The endpoint could not be read although it should be reachable (exit 2)."""


# --------------------------------------------------------------------------- guards


def validate_base_url(url: str) -> str:
    """https only. The single exception is exactly http://127.0.0.1[:port] so the checker can be tested."""
    try:
        p = urllib.parse.urlsplit(url or "")
        host, scheme = p.hostname, p.scheme
        p.port  # noqa: B018 -- raises ValueError on a malformed port
    except ValueError as exc:
        raise Refused(f"unusable URL: {exc}") from None
    if p.username or p.password or p.query or p.fragment:
        raise Refused("the URL must not contain credentials, a query or a fragment")
    if scheme == "https" and host:
        pass
    elif scheme == "http" and host == "127.0.0.1":
        pass
    else:
        raise Refused("refused: only an https:// URL (or http://127.0.0.1 for tests) is accepted")
    return f"{scheme}://{p.netloc}{p.path.rstrip('/')}"


def validate_webhook_url(url: str) -> str:
    p = urllib.parse.urlsplit(url or "")
    if p.scheme != "https" or not p.hostname:
        raise Refused(f"{WEBHOOK_ENV} must be an https:// URL")
    return url


# --------------------------------------------------------------------------- HTTP


class _NoOperatorRedirects(urllib.request.HTTPRedirectHandler):
    """Keep authenticated metrics requests on the exact configured endpoint."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _get_json(url: str, key: str, timeout: float, retries: int, backoff: float) -> dict:
    """GET + JSON. 401/403/404/503 -> Refused (our configuration or the deployment's version). Network errors,
    timeouts, other 5xx and invalid JSON are retried, then -> Blind."""
    last = "unknown error"
    opener = urllib.request.build_opener(_NoOperatorRedirects)
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, headers={HEADER: key, "Accept": "application/json"}, method="GET")
        try:
            with opener.open(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("not a JSON object")
            return payload
        except urllib.error.HTTPError as exc:
            exc.close()
            path = urllib.parse.urlsplit(url).path
            if 300 <= exc.code < 400:
                raise Refused(f"{path}: HTTP {exc.code}: redirects are disabled for operator requests") from None
            if exc.code in (401, 403):
                raise Refused(f"{path}: HTTP {exc.code}: the operator key was not accepted") from None
            if exc.code == 404:
                raise Refused(f"{path}: HTTP 404: this deployment does not have the endpoint (PR-4 code not deployed?)") from None
            if exc.code == 503:
                raise Refused(f"{path}: HTTP 503: operator authentication is not configured on the deployment") from None
            last = f"HTTP {exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError, http.client.IncompleteRead) as exc:
            last = type(exc).__name__
        except ValueError as exc:  # invalid JSON / not an object
            last = f"invalid response ({type(exc).__name__})"
        if attempt < retries:
            time.sleep(backoff)
    raise Blind(f"{urllib.parse.urlsplit(url).path}: could not be read after {retries + 1} attempts ({last})")


# --------------------------------------------------------------------------- schema


def _need(d: dict, *path: str):
    cur = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            raise Refused(f"unexpected response shape: missing {'.'.join(path)}")
        cur = cur[p]
    return cur


def _int(d: dict, *path: str) -> int:
    v = _need(d, *path)
    if isinstance(v, bool) or not isinstance(v, int):
        raise Refused(f"unexpected response shape: {'.'.join(path)} is not an integer")
    return v


def _int_or_none(d: dict, *path: str):
    v = _need(d, *path)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, int):
        raise Refused(f"unexpected response shape: {'.'.join(path)} is neither an integer nor null")
    return v


# --------------------------------------------------------------------------- evaluation


class Finding:
    def __init__(self, level: int, signal: str, text: str):
        self.level, self.signal, self.text = level, signal, text


def _age_finding(signal: str, age, warn_s: int, page_s: int) -> Finding:
    if age is None:
        return Finding(OK, signal, "nothing waiting")
    if age >= page_s:
        return Finding(PAGE, signal, f"oldest waiting {age}s (page at >= {page_s}s)")
    if age >= warn_s:
        return Finding(WARN, signal, f"oldest waiting {age}s (warn at >= {warn_s}s)")
    return Finding(OK, signal, f"oldest waiting {age}s")


def evaluate_dispatch(d: dict, *, queue_warn: int, queue_page: int) -> list[Finding]:
    out: list[Finding] = []
    unknown = _int(d, "states", "unknown")
    out.append(
        Finding(PAGE, "unknown_outcomes", f"{unknown} dispatch(es) in `unknown`: reconcile each by Message-ID; never resend")
        if unknown > 0 else Finding(OK, "unknown_outcomes", "0 in `unknown`")
    )
    stale = _int(d, "sending", "stale_lease_expired")
    out.append(
        Finding(WARN, "stale_sending", f"{stale} `sending` row(s) past the lease: lease recovery may not be running")
        if stale > 0 else Finding(OK, "stale_sending", "0 expired-lease `sending` rows")
    )
    out.append(_age_finding("queue_ready_to_send", _int_or_none(d, "queue", "oldest_ready_to_send_age_seconds"), queue_warn, queue_page))
    out.append(_age_finding("queue_awaiting_generation", _int_or_none(d, "queue", "oldest_awaiting_generation_age_seconds"), queue_warn, queue_page))
    # Informational only. This counter holds every state outside the six the endpoint knows, which today means
    # `awaiting_approval` (held drafts) AND `cancelled`: it can only grow, so it is never an alert.
    held_and_cancelled = _int(d, "unrecognized_state_rows")
    out.append(Finding(OK, "held_and_cancelled_drafts", f"{held_and_cancelled} row(s) in unrecognized states (held + cancelled drafts are mixed here; NOT alertable)"))
    return out


def evaluate_failed_rate(d: dict, state_file: str | None, *, now: float, max_delta: int) -> list[Finding]:
    """`outcomes.failed_not_sent` is a cumulative count. A rate needs two samples: with --state-file the count
    is compared with the previous run's."""
    if not state_file:
        return [Finding(OK, "dispatch_failed_rate", "not evaluated (no --state-file; the endpoint reports a cumulative count only)")]
    failed = _int(d, "outcomes", "failed_not_sent")
    prev = None
    try:
        with open(state_file, encoding="utf-8") as fh:
            prev = json.load(fh)
        if not (isinstance(prev, dict) and isinstance(prev.get("failed"), int) and isinstance(prev.get("at"), (int, float))):
            prev = None
    except (OSError, ValueError):
        prev = None
    tmp = f"{state_file}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"failed": failed, "at": now}, fh)
        os.replace(tmp, state_file)
    except OSError as exc:
        return [Finding(WARN, "dispatch_failed_rate", f"state file not writable ({type(exc).__name__}); rate not evaluated")]
    if prev is None:
        return [Finding(OK, "dispatch_failed_rate", f"first sample recorded ({failed} failed in total)")]
    delta = failed - prev["failed"]
    minutes = max(0.0, (now - prev["at"]) / 60.0)
    if delta < 0:
        return [Finding(OK, "dispatch_failed_rate", "counter went down (rows removed?): baseline reset")]
    text = f"{delta} new failed dispatch(es) in {minutes:.0f} min (warn at >= {max_delta})"
    return [Finding(WARN if delta >= max_delta else OK, "dispatch_failed_rate", text)]


def evaluate_worker(w: dict) -> list[Finding]:
    status = _need(w, "summary", "heartbeat_status")
    fresh = _int(w, "summary", "fresh")
    if status not in ("fresh", "stale", "stopped", "no_instances_recorded"):
        raise Refused("unexpected response shape: summary.heartbeat_status has an unknown value")
    if fresh == 0:
        why = {
            "stale": "every recorded process has a stale heartbeat",
            "stopped": "every recorded process recorded a graceful stop",
            "no_instances_recorded": "no scheduler process has ever recorded a heartbeat",
        }.get(status, "no fresh heartbeat")
        return [Finding(PAGE, "worker_heartbeat", f"no fresh worker heartbeat: {why}")]
    if fresh > 1:
        roles = _need(w, "summary", "roles_with_multiple_fresh_instances")
        return [Finding(WARN, "worker_heartbeat", f"{fresh} fresh scheduler processes (intended: exactly 1); roles with several: {roles}. Normal for seconds during a deploy.")]
    return [Finding(OK, "worker_heartbeat", "exactly 1 fresh scheduler process")]


# --------------------------------------------------------------------------- run


def render(findings: list[Finding], host: str) -> str:
    lines = [f"c95 alert check against {host}"]
    lines += [f"[{_LEVEL_NAME[f.level]}] {f.signal}: {f.text}" for f in findings]
    worst = max((f.level for f in findings), default=OK)
    lines.append({OK: "RESULT: OK", WARN: "RESULT: WARN", PAGE: "RESULT: PAGE"}[worst])
    return "\n".join(lines)


def send_webhook(url: str, text: str, timeout: float) -> str | None:
    """POST {"text": ...}. Returns None on success, else the exception class name (never the URL)."""
    req = urllib.request.Request(
        url, data=json.dumps({"text": text}).encode("utf-8"), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout):  # noqa: S310 -- https validated
            return None
    except Exception as exc:  # noqa: BLE001 -- notification failure must not hide the alert itself
        return type(exc).__name__


def run(argv: list[str] | None = None, *, env: dict | None = None, now_fn=time.time, out=sys.stdout, err=sys.stderr) -> int:
    ap = argparse.ArgumentParser(description="Read-only alert checker for the Mailer operator endpoints.")
    ap.add_argument("--base-url", required=True, help="https://<api-host> (http://127.0.0.1:<port> is accepted for tests)")
    ap.add_argument("--queue-warn-seconds", type=int, default=300, help="oldest waiting dispatch: WARN at (default 300 = 20 missed 15 s polls)")
    ap.add_argument("--queue-page-seconds", type=int, default=900, help="oldest waiting dispatch: PAGE at (default 900 = the lease length)")
    ap.add_argument("--state-file", default=None, help="enables the failed-dispatch delta between two runs")
    ap.add_argument("--max-failed-delta", type=int, default=5, help="WARN when this many new failed dispatches appeared since the previous run")
    ap.add_argument("--timeout", type=float, default=15.0)
    ap.add_argument("--retries", type=int, default=2)
    ap.add_argument("--retry-backoff", type=float, default=2.0)
    env = os.environ if env is None else env
    try:
        args = ap.parse_args(argv)
        if not (0 < args.queue_warn_seconds <= args.queue_page_seconds):
            raise Refused("--queue-warn-seconds must be > 0 and <= --queue-page-seconds")
        base = validate_base_url(args.base_url)
        key = env.get(KEY_ENV, "")
        if not key.strip():
            raise Refused(f"{KEY_ENV} is not set (the operator key is read from the environment only)")
        webhook = validate_webhook_url(env[WEBHOOK_ENV]) if env.get(WEBHOOK_ENV) else None
    except Refused as exc:
        print(f"REFUSED: {exc}", file=err)
        return USAGE
    except SystemExit as exc:  # argparse already printed its message
        return USAGE if exc.code not in (0, None) else 0

    host = urllib.parse.urlsplit(base).netloc
    try:
        dispatch = _get_json(base + DISPATCH_PATH, key, args.timeout, args.retries, args.retry_backoff)
        worker = _get_json(base + WORKER_PATH, key, args.timeout, args.retries, args.retry_backoff)
        findings = evaluate_dispatch(dispatch, queue_warn=args.queue_warn_seconds, queue_page=args.queue_page_seconds)
        findings += evaluate_failed_rate(dispatch, args.state_file, now=now_fn(), max_delta=args.max_failed_delta)
        findings += evaluate_worker(worker)
    except Refused as exc:
        print(f"REFUSED: {exc}", file=err)
        return USAGE
    except Blind as exc:
        findings = [Finding(PAGE, "endpoint_unreadable", str(exc))]

    text = render(findings, host)
    print(text, file=out)
    code = max((f.level for f in findings), default=OK)
    if code != OK and webhook:
        failure = send_webhook(webhook, text, args.timeout)
        if failure:
            print(f"note: the webhook notification failed ({failure}); the exit code still reports the result", file=err)
    return code


if __name__ == "__main__":
    sys.exit(run())
