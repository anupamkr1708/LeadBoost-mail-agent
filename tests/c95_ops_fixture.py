"""Synthetic fixture for scripts/c95_ops_measure.py. Every text column holds a canary so a test can prove that no
free text reaches the report. Times are relative to FIXED_NOW. Known answers are listed in KNOWN."""

from datetime import datetime, timedelta, timezone

from sqlalchemy import JSON, Boolean, DateTime, Integer, String, Text, insert, text

from mailer_agent import models

CANARY = "CANARY-TEXT-9f3a"
FIXED_NOW = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
SINCE = FIXED_NOW - timedelta(hours=24)
TABLES = ["external_dispatches", "messages", "unmatched_inbound_messages", "worker_runtime_status", "worker_cycle_status"]
_seq = [0]


def make_schema(engine):
    if engine.dialect.name == "postgresql":      # PostgreSQL enforces the foreign keys of the real schema
        models.Base.metadata.create_all(engine)
    else:
        models.Base.metadata.create_all(engine, tables=[models.Base.metadata.tables[t] for t in TABLES])


def put(conn, tablename, **values):
    tb = models.Base.metadata.tables[tablename]
    row = dict(values)
    for col in tb.c:
        if col.name in row or col.primary_key or col.nullable or col.default is not None or col.server_default is not None:
            continue
        _seq[0] += 1
        t = col.type
        if isinstance(t, (String, Text)):
            row[col.name] = f"{CANARY}-{_seq[0]}"
        elif isinstance(t, Integer):
            row[col.name] = 1
        elif isinstance(t, Boolean):
            row[col.name] = False
        elif isinstance(t, DateTime):
            row[col.name] = SINCE
        elif isinstance(t, JSON):
            row[col.name] = {"c": CANARY}
        else:
            raise AssertionError(f"fixture cannot fill {tablename}.{col.name} ({t})")
    conn.execute(insert(tb).values(**row))


def dispatch(conn, state, created, updated=None, **kw):
    _seq[0] += 1
    put(conn, "external_dispatches", state=state, created_at=created, updated_at=updated,
        idempotency_key=f"k{_seq[0]}", public_reference=f"r{_seq[0]}", external_action_id=f"a{_seq[0]}", **kw)


def load_known(conn):
    if conn.dialect.name == "postgresql":        # synthetic rows have no parent contacts/mailboxes: skip FK checks
        conn.execute(text("SET session_replication_role = replica"))
    now = FIXED_NOW
    inside = now - timedelta(hours=2)
    for i in range(1, 26):                      # 25 plain sent rows, durations 1..25 s
        dispatch(conn, "sent", inside, inside + timedelta(seconds=i), content_approval_required=False)
    dispatch(conn, "sent", inside, inside - timedelta(seconds=5), content_approval_required=False)  # negative duration
    dispatch(conn, "sent", inside, None, content_approval_required=False)                           # NULL updated_at
    for _ in range(5):                          # managed replies: approved -> sent 10 s
        dispatch(conn, "sent", inside, now - timedelta(hours=1) + timedelta(seconds=10),
                 content_approval_required=True, approved_at=now - timedelta(hours=1))
    for _ in range(2):
        dispatch(conn, "failed", inside, inside)
    dispatch(conn, "unknown", inside, inside)
    dispatch(conn, "cancelled", inside, inside)
    for age in (3600, 100, 50):
        dispatch(conn, "queued", now - timedelta(seconds=age))
    dispatch(conn, "awaiting_approval", now - timedelta(seconds=7000))
    dispatch(conn, "sending", now - timedelta(seconds=300), claimed_at=(now - timedelta(seconds=120)).replace(tzinfo=None))
    # outside the cohort: before the window, and exactly at 'until' (exclusive)
    dispatch(conn, "sent", SINCE - timedelta(hours=1), SINCE - timedelta(hours=1) + timedelta(seconds=999))
    dispatch(conn, "queued", now - timedelta(days=10))
    dispatch(conn, "sent", now, now + timedelta(seconds=1))
    for i in range(6):
        put(conn, "messages", direction="inbound", created_at=inside + timedelta(minutes=i))
    put(conn, "messages", direction="outbound", created_at=inside)
    put(conn, "messages", direction="inbound", created_at=SINCE - timedelta(days=2))
    put(conn, "unmatched_inbound_messages", created_at=now - timedelta(seconds=7200))
    put(conn, "unmatched_inbound_messages", created_at=now - timedelta(seconds=60))
    put(conn, "unmatched_inbound_messages", created_at=now - timedelta(seconds=600), resolved_at=now - timedelta(seconds=10))
    put(conn, "worker_runtime_status", role="dispatch", heartbeat_at=now - timedelta(seconds=30), stopped_at=None)
    put(conn, "worker_runtime_status", role="dispatch", heartbeat_at=now - timedelta(seconds=5000), stopped_at=now - timedelta(seconds=4000))
    put(conn, "worker_runtime_status", role="inbound", heartbeat_at=now - timedelta(seconds=900), stopped_at=None)
    put(conn, "worker_cycle_status", kind="dispatch", last_cycle_at=now - timedelta(seconds=45), last_outcome="ok", consecutive_unhealthy_cycles=0)
    put(conn, "worker_cycle_status", kind="dispatch", last_cycle_at=now - timedelta(seconds=900), last_outcome="error", consecutive_unhealthy_cycles=3)
