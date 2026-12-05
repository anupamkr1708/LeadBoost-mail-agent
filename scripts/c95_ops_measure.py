#!/usr/bin/env python3
"""Read-only local operational measurements for the Mailer database (V6C slice D).

Reads ONLY the columns named in the table definitions below; no free-text column (error_message, subject, body,
addresses, Message-IDs, idempotency keys, public references) is ever selected, so the output holds counts, ages,
fixed state labels and timestamps. It writes nothing to the database (see open_readonly_engine) and adds no
instrumentation or schema. Percentiles are computed locally from selected timestamps, so the same code runs on
SQLite and PostgreSQL. Usage and the metric definitions: docs/OPS_MEASUREMENTS.md.

    export OPS_DB_URL='postgresql://postgres:...@127.0.0.1:56432/mailer_agent_test'   # a local Docker PostgreSQL
    python scripts/c95_ops_measure.py --window-hours 24 --out-dir "$HOME/ops-out"
"""

import argparse
import json
import math
import os
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy import Boolean, DateTime, Integer, String, and_, create_engine, func, or_, select, table, text
from sqlalchemy import column as sa_column
from sqlalchemy.engine import Connection, Engine, make_url

DEFAULT_MIN_N = 20
DEFAULT_MAX_ROWS = 200_000
LOCAL_HOSTS = {None, "", "localhost", "127.0.0.1", "::1"}
REPORT_VERSION = "1"


# ------------------------------------------------------------------------------ time and statistics
def aware(dt: Optional[datetime]) -> Optional[datetime]:
    """Naive timestamps are treated as UTC (the services write UTC; some columns are timezone-naive)."""
    if dt is None:
        return None
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def parse_instant(text_value: str) -> datetime:
    dt = datetime.fromisoformat(text_value.replace("Z", "+00:00"))
    return aware(dt)  # type: ignore[return-value]


def resolve_window(since: Optional[str], until: Optional[str], window_hours: float, now: Optional[str]
                   ) -> Tuple[datetime, datetime, datetime]:
    """Return (since, until, now). The window is [since, until): since inclusive, until exclusive."""
    now_dt = parse_instant(now) if now else datetime.now(timezone.utc)
    until_dt = parse_instant(until) if until else now_dt
    since_dt = parse_instant(since) if since else until_dt - timedelta(hours=window_hours)
    if since_dt >= until_dt:
        raise ValueError("--since must be earlier than --until")
    return since_dt, until_dt, now_dt


def percentile_nearest_rank(sorted_values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile (q in (0,1]); defined for any n >= 1 and never interpolates."""
    return sorted_values[max(1, math.ceil(q * len(sorted_values))) - 1]


def summarize_durations(values: Sequence[float], min_n: int, excluded: Optional[Dict[str, int]] = None) -> dict:
    """P50/P95 in seconds by nearest rank. Percentiles are withheld below min_n observations."""
    n = len(values)
    out: Dict[str, Any] = {"n": n, "unit": "seconds", "method": "nearest-rank", "excluded": excluded or {}}
    if n == 0:
        out.update(reported=False, reason="no observations")
    elif n < min_n:
        out.update(reported=False, reason=f"n={n} is below the minimum {min_n}; percentiles withheld")
    else:
        s = sorted(values)
        out.update(reported=True, p50=round(percentile_nearest_rank(s, 0.50), 3),
                   p95=round(percentile_nearest_rank(s, 0.95), 3), max=round(s[-1], 3))
    return out


def seconds_between(later: Optional[datetime], earlier: Optional[datetime], excluded: Dict[str, int]) -> Optional[float]:
    if later is None or earlier is None:
        excluded["missing_timestamp"] = excluded.get("missing_timestamp", 0) + 1
        return None
    d = (aware(later) - aware(earlier)).total_seconds()  # type: ignore[operator]
    if d < 0:
        excluded["negative_duration"] = excluded.get("negative_duration", 0) + 1
        return None
    return d


def share(numerator: int, denominator: int, what: str) -> dict:
    if denominator == 0:
        return {"value": None, "numerator": numerator, "denominator": 0, "reason": f"zero denominator: no {what}"}
    return {"value": round(numerator / denominator, 4), "numerator": numerator, "denominator": denominator}


def age_seconds(now: datetime, ts: Optional[datetime]) -> Optional[float]:
    return None if ts is None else round((now - aware(ts)).total_seconds(), 1)  # type: ignore[operator]


# ------------------------------------------------------------------------------- read-only connection
def open_readonly_engine(url: str, allow_remote: bool = False, statement_timeout_ms: int = 30_000) -> Tuple[Engine, dict]:
    """SQLite: file opened with mode=ro plus PRAGMA query_only. PostgreSQL: default_transaction_read_only=on,
    a statement timeout, and SET TRANSACTION READ ONLY on every connection. Non-loopback hosts are refused
    unless allow_remote is set (so a production URL in the environment cannot be hit by accident)."""
    u = make_url(url)
    backend = u.get_backend_name()
    if backend == "sqlite":
        path = u.database
        if not path or path == ":memory:":
            raise ValueError("SQLite needs a file path (a read-only open of :memory: is meaningless)")
        if not os.path.isfile(path):
            raise ValueError("SQLite file does not exist")
        eng = create_engine("sqlite://", creator=lambda: sqlite3.connect(f"file:{path}?mode=ro", uri=True))
        from sqlalchemy import event

        @event.listens_for(eng, "connect")
        def _ro(dbapi_conn, _):  # pragma: no cover - exercised through the tests
            dbapi_conn.execute("PRAGMA query_only=ON")

        return eng, {"dialect": "sqlite", "target": "local file", "read_only": "mode=ro + PRAGMA query_only"}
    if backend != "postgresql":
        raise ValueError(f"unsupported database backend {backend!r} (sqlite and postgresql only)")
    # libpq can route through a host address or a service file independently of the URL host.
    if {"hostaddr", "service", "dbname"} & u.query.keys() or os.getenv("PGHOSTADDR") or os.getenv("PGSERVICE"):
        raise ValueError("use a single PostgreSQL host; hostaddr, service and dbname overrides are unsupported")
    query_host = u.query.get("host")
    if query_host is not None and u.host:
        raise ValueError("specify the PostgreSQL host only once")
    host = u.host or query_host or os.getenv("PGHOST") or "127.0.0.1"
    if not isinstance(host, str) or "," in host:
        raise ValueError("specify a single PostgreSQL host")
    local = host in LOCAL_HOSTS or host.startswith("/")
    if not local and not allow_remote:
        raise ValueError("refusing a non-loopback PostgreSQL host without --allow-remote")
    u = u.difference_update_query(["host"]).set(drivername="postgresql+psycopg2")
    eng = create_engine(u, connect_args={"host": host, "options": f"-c default_transaction_read_only=on -c statement_timeout={statement_timeout_ms}"})
    return eng, {"dialect": "postgresql", "target": "local" if local else "REMOTE (--allow-remote)",
                 "read_only": "default_transaction_read_only=on + SET TRANSACTION READ ONLY + statement_timeout"}


def begin_readonly(engine: Engine) -> Connection:
    conn = engine.connect()
    if engine.dialect.name == "postgresql":
        conn.execute(text("SET TRANSACTION READ ONLY"))
    return conn


# --------------------------------------------------------------------------------------- reporting
def metric(mid: str, kind: str, definition: dict, **result: Any) -> dict:
    return {"id": mid, "kind": kind, "definition": definition, **result}


def unsupported(mid: str, why: str, would_need: str) -> dict:
    return {"id": mid, "kind": "unsupported", "reason": why, "would_need": would_need}


def _fmt(v: Any) -> str:
    return json.dumps(v, default=str, sort_keys=True)


def render_markdown(report: dict) -> str:
    L = [f"# Local operational measurements: {report['service']}", "",
         "Synthetic or local data only unless you pointed it at a database yourself. Gauges are 'as of now'; "
         "rates and latencies describe the creation-time cohort in the window. A latency or rate printed here is "
         "a measurement of THIS database over THIS window; it is not a service-level claim.", "",
         f"- Database: {report['database']['dialect']} ({report['database']['target']}); protection: "
         f"{report['database']['read_only']}",
         f"- Window: {report['window']['since']} to {report['window']['until']} (since inclusive, until exclusive); "
         f"now = {report['window']['now']}",
         f"- Minimum observations for P50/P95: {report['min_n']}; row cap per query: {report['max_rows']}",
         f"- Run status: {report['run_status']}", ""]
    for m in report["metrics"]:
        L.append(f"## {m['id']} ({m['kind']})")
        if m["kind"] == "unsupported":
            L += [f"Not measured: {m['reason']}", f"Would need: {m['would_need']}", ""]
            continue
        d = m["definition"]
        L.append("Definition: " + "; ".join(f"{k}: {v}" for k, v in d.items()))
        res = {k: v for k, v in m.items() if k not in ("id", "kind", "definition")}
        L += ["", "```json", json.dumps(res, indent=2, default=str, sort_keys=True), "```", ""]
    L += ["## Notes to fill in by hand", "", "- What was running during the window:", "- Anything unusual (deploys, restarts):",
          "- Decision or follow-up:", ""]
    return "\n".join(L) + "\n"


def run_cli(service: str, collect, argv: Optional[Sequence[str]]) -> int:
    p = argparse.ArgumentParser(description=f"Read-only local operational measurements for the {service} database.")
    p.add_argument("--db-url-env", default="OPS_DB_URL", help="environment variable holding the database URL "
                   "(never pass a URL on the command line: it would land in shell history)")
    p.add_argument("--since"); p.add_argument("--until")
    p.add_argument("--window-hours", type=float, default=24.0)
    p.add_argument("--now", help="ISO instant used as 'now' (default: the real clock); for reproducible runs")
    p.add_argument("--min-n", type=int, default=DEFAULT_MIN_N)
    p.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS)
    p.add_argument("--stuck-after-s", type=int, default=300)
    p.add_argument("--allow-remote", action="store_true")
    p.add_argument("--out-dir", required=True)
    a = p.parse_args(argv)
    url = os.environ.get(a.db_url_env)
    if not url:
        print(f"ERROR: set {a.db_url_env} to the database URL (read-only user recommended).", file=sys.stderr)
        return 2
    try:
        since, until, now = resolve_window(a.since, a.until, a.window_hours, a.now)
        engine, dbinfo = open_readonly_engine(url, allow_remote=a.allow_remote)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    report = {"report_version": REPORT_VERSION, "service": service, "database": dbinfo,
              "window": {"since": since.isoformat(), "until": until.isoformat(), "now": now.isoformat()},
              "min_n": a.min_n, "max_rows": a.max_rows, "stuck_after_s": a.stuck_after_s, "metrics": []}
    try:
        with begin_readonly(engine) as conn:
            report["metrics"] = collect(conn, now, since, until, a)
        report["run_status"] = "complete"
    except Exception as exc:  # report the class only: messages can carry connection details
        print(f"ERROR: measurement failed ({type(exc).__name__}); nothing was written to the database.", file=sys.stderr)
        return 1
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "ops_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str, sort_keys=True)
        fh.write("\n")
    md = render_markdown(report)
    with open(os.path.join(a.out_dir, "ops_report.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)
    return 0


SERVICE = "mailer"

dispatches = table(
    "external_dispatches", sa_column("state", String), sa_column("created_at", DateTime(timezone=True)),
    sa_column("updated_at", DateTime(timezone=True)), sa_column("claimed_at", DateTime(timezone=True)),
    sa_column("approved_at", DateTime(timezone=True)), sa_column("content_approval_required", Boolean))
messages = table("messages", sa_column("direction", String), sa_column("created_at", DateTime(timezone=True)),
                 sa_column("mailbox_id", Integer), sa_column("message_id_header", String))
unmatched = table("unmatched_inbound_messages", sa_column("created_at", DateTime(timezone=True)),
                  sa_column("resolved_at", DateTime(timezone=True)), sa_column("mailbox_id", Integer),
                  sa_column("message_id_header", String))
runtime = table("worker_runtime_status", sa_column("role", String), sa_column("heartbeat_at", DateTime(timezone=True)),
                sa_column("stopped_at", DateTime(timezone=True)))
cycles = table("worker_cycle_status", sa_column("kind", String), sa_column("last_cycle_at", DateTime(timezone=True)),
               sa_column("last_outcome", String), sa_column("consecutive_unhealthy_cycles", Integer))

IN_FLIGHT = ("queued", "generating", "awaiting_approval", "sending")
RESOLVED = ("sent", "failed", "unknown")
TERMINAL = RESOLVED + ("cancelled",)
ALL_STATES = IN_FLIGHT + TERMINAL


def collect(conn: Connection, now: datetime, since: datetime, until: datetime, a: argparse.Namespace) -> List[dict]:
    out: List[dict] = []
    window = {"window": f"created_at in [{since.isoformat()}, {until.isoformat()})"}

    # ---- gauges (as of now, not windowed)
    rows = conn.execute(select(dispatches.c.state, func.count(), func.min(dispatches.c.created_at),
                               func.min(dispatches.c.claimed_at)).group_by(dispatches.c.state)).all()
    by_state = {r[0]: {"count": r[1], "oldest_created_age_s": age_seconds(now, r[2]),
                       "oldest_claim_age_s": age_seconds(now, r[3])} for r in rows}
    gauge = {"queued": "oldest_created_age_s", "generating": "oldest_created_age_s",
             "awaiting_approval": "oldest_created_age_s", "unknown": "oldest_created_age_s",
             "sending": "oldest_claim_age_s"}
    out.append(metric("dispatch_backlog_gauge", "gauge", {
        "population": "every external_dispatches row, all time, by current state", "window": "none: as of now",
        "timestamp_origin": "created_at (claimed_at for 'sending': lease age)", "unit": "count; seconds",
        "note": "a gauge, not an event rate; 'awaiting_approval' is a human wait, not a backlog; 'unknown' rows "
                "have no reconciliation marker so the oldest one may be long resolved by an operator"},
        counts={s: by_state.get(s, {}).get("count", 0) for s in ALL_STATES},
        oldest_age_s={s: by_state.get(s, {}).get(k) for s, k in gauge.items()},
        unrecognised_states=sorted(set(by_state) - set(ALL_STATES))))

    rt = conn.execute(select(runtime.c.role, func.count(), func.max(runtime.c.heartbeat_at))
                      .where(runtime.c.stopped_at.is_(None)).group_by(runtime.c.role)).all()
    cy = conn.execute(select(cycles.c.kind, func.max(cycles.c.last_cycle_at),
                             func.max(cycles.c.consecutive_unhealthy_cycles)).group_by(cycles.c.kind)).all()
    out.append(metric("worker_health_gauge", "gauge", {
        "population": "worker_runtime_status rows with stopped_at NULL (freshest heartbeat per role); "
                      "worker_cycle_status (freshest cycle per kind)", "window": "none: as of now",
        "timestamp_origin": "heartbeat_at / last_cycle_at, both OVERWRITTEN in place", "unit": "seconds; count",
        "note": "a stale heartbeat is the signal; a fresh heartbeat is not a successful cycle; a cycle is not SMTP acceptance"},
        roles={r[0]: {"unstopped_rows": r[1], "freshest_heartbeat_age_s": age_seconds(now, r[2])} for r in rt},
        cycle_kinds={r[0]: {"freshest_cycle_age_s": age_seconds(now, r[1]), "max_consecutive_unhealthy_cycles": r[2]}
                     for r in cy}))

    um = conn.execute(select(func.count(), func.min(unmatched.c.created_at)).where(unmatched.c.resolved_at.is_(None))).one()
    out.append(metric("unmatched_inbound_open_gauge", "gauge", {
        "population": "unmatched_inbound_messages with resolved_at NULL", "window": "none: as of now",
        "timestamp_origin": "created_at", "unit": "count; seconds",
        "note": "inbound mail the IMAP poll could not attribute: the 'ambiguous inbound' signal"},
        open_count=um[0], oldest_age_s=age_seconds(now, um[1])))

    # ---- event cohort: dispatches created in the window
    states = dict(conn.execute(select(dispatches.c.state, func.count()).where(and_(
        dispatches.c.created_at >= since, dispatches.c.created_at < until)).group_by(dispatches.c.state)).all())
    c = {s: states.get(s, 0) for s in ALL_STATES}
    accepted = sum(states.values())
    resolved, terminal, in_flight = (sum(c[s] for s in grp) for grp in (RESOLVED, TERMINAL, IN_FLIGHT))
    out.append(metric("dispatch_cohort_outcomes", "rate", {
        "population": "external_dispatches rows created in the window (accepted by the API; NOT sent)", **window,
        "timestamp_origin": "created_at", "terminal_state": "sent, failed, unknown, cancelled",
        "denominator": "resolved = sent+failed+unknown (excludes cancelled and in-flight rows)", "unit": "share (0-1) and counts",
        "note": "rows still in flight at 'now' are excluded from every share (right-censored), which biases the "
                "shares toward fast outcomes for recent windows; 'failed' includes sends refused because live "
                "sending was disabled, so it is not 'SMTP attempted and rejected'; 'sent' is SMTP acceptance, not delivery"},
        accepted_n=accepted, in_flight_n=in_flight, terminal_n=terminal, counts=c,
        sent_share_of_resolved=share(c["sent"], resolved, "resolved dispatches"),
        failed_share_of_resolved=share(c["failed"], resolved, "resolved dispatches"),
        unknown_share_of_resolved=share(c["unknown"], resolved, "resolved dispatches"),
        unrecognised_states=sorted(set(states) - set(ALL_STATES))))

    def sent_durations(origin_col, extra=None):
        cond = [dispatches.c.state == "sent", dispatches.c.created_at >= since, dispatches.c.created_at < until]
        if extra is not None:
            cond.append(extra)
        q = select(dispatches.c.updated_at, origin_col).where(and_(*cond)).limit(a.max_rows)
        rows = conn.execute(q).all()
        ex: Dict[str, int] = {}
        vals = [d for d in (seconds_between(r[0], r[1], ex) for r in rows) if d is not None]
        s = summarize_durations(vals, a.min_n, ex)
        s["truncated_at_max_rows"] = len(rows) >= a.max_rows
        return s

    out.append(metric("latency_created_to_sent_proxy", "latency", {
        "population": "state='sent' rows created in the window with content_approval_required false or NULL", **window,
        "timestamp_origin": "created_at (API accepted)", "terminal_state": "sent; end time = updated_at",
        "unit": "seconds", "note": "PROXY: no sent_at column exists. updated_at is overwritten by any later write to the "
                                   "row, so this can overstate; it includes worker poll wait and SMTP time"},
        **sent_durations(dispatches.c.created_at, or_(dispatches.c.content_approval_required.is_(False),
                                                      dispatches.c.content_approval_required.is_(None)))))
    out.append(metric("latency_approved_to_sent_proxy", "latency", {
        "population": "state='sent' rows created in the window with approved_at set (managed replies)", **window,
        "timestamp_origin": "approved_at (release)", "terminal_state": "sent; end time = updated_at", "unit": "seconds",
        "note": "same updated_at proxy caveat; excludes the human wait before approval"},
        **sent_durations(dispatches.c.approved_at, dispatches.c.approved_at.is_not(None))))

    stored = select(func.count()).where(messages.c.direction == "inbound",
                                        messages.c.created_at >= since, messages.c.created_at < until)
    # A retained identity owns the arrival at its original retention time, even across window boundaries.
    retained_identity = select(1).where(unmatched.c.mailbox_id == messages.c.mailbox_id,
                                        unmatched.c.message_id_header == messages.c.message_id_header).exists()
    initially_unmatched = select(func.count()).where(unmatched.c.created_at >= since, unmatched.c.created_at < until)
    inbound, direct, um_new = conn.execute(select(
        stored.scalar_subquery(), stored.where(~retained_identity).scalar_subquery(), initially_unmatched.scalar_subquery()
    )).one()
    hours = (until - since).total_seconds() / 3600
    out.append(metric("inbound_volume", "rate", {
        "population": "messages with direction='inbound' stored in the window; unmatched_inbound_messages created in it",
        **window, "timestamp_origin": "created_at = when the poll stored it, not the sender's Date header",
        "unit": "count and count per hour", "denominator": "hours for throughput; first-recorded arrivals for unmatched share"},
        stored_inbound_n=inbound, stored_inbound_per_hour=round(inbound / hours, 4),
        unmatched_inbound_n=um_new, unmatched_share_of_arrivals=share(um_new, direct + um_new, "inbound arrivals")))

    out += [
        unsupported("queue_wait_time", "claimed_at is cleared when the worker writes a terminal state, so created->claimed "
                    "cannot be rebuilt for finished rows", "a persisted claimed/started timestamp that survives completion"),
        unsupported("send_retries_per_dispatch", "external_dispatches has no attempt counter", "an attempts column or an "
                    "append-only attempt log"),
        unsupported("sent_at_exact_latency", "no sent_at column; only the updated_at proxy above", "a sent_at timestamp"),
        unsupported("worker_heartbeat_gaps_over_time", "heartbeat_at and cycle columns are overwritten in place",
                    "an append-only heartbeat or cycle history"),
        unsupported("delivery_bounce_rate", "bounces and inbox delivery are not observed anywhere", "bounce ingestion (a separate decision)"),
        unsupported("cost_per_completed_workflow", "no token, model, price or attribution columns are persisted",
                    "persisted usage per generation with model and a dated price table"),
    ]
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_cli(SERVICE, collect, argv)


if __name__ == "__main__":
    raise SystemExit(main())
