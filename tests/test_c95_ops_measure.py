"""scripts/c95_ops_measure.py on a synthetic SQLite database with hand-computed answers.

These numbers demonstrate the arithmetic and the edge cases (nulls, negative durations, window boundaries, empty
windows, below-minimum samples). They are fixture results, not performance measurements of any service.
"""

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
from sqlalchemy import create_engine, text

from tests import c95_ops_fixture as fx

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "c95_ops_measure.py"
spec = importlib.util.spec_from_file_location("c95_ops_measure", SCRIPT)
ops = importlib.util.module_from_spec(spec)
sys.modules["c95_ops_measure"] = ops
spec.loader.exec_module(ops)


def _db(tmp_path, populate=True, name="ops.db"):
    path = tmp_path / name
    eng = create_engine(f"sqlite:///{path}")
    fx.make_schema(eng)
    if populate:
        with eng.begin() as conn:
            fx.load_known(conn)
    eng.dispose()
    return path


def _run(path, min_n=20, hours=24.0):
    eng, _ = ops.open_readonly_engine(f"sqlite:///{path}")
    args = type("A", (), {"min_n": min_n, "max_rows": 200000, "stuck_after_s": 300})()
    with ops.begin_readonly(eng) as conn:
        res = ops.collect(conn, fx.FIXED_NOW, fx.FIXED_NOW - ops.timedelta(hours=hours), fx.FIXED_NOW, args)
    return {m["id"]: m for m in res}


def assert_known_answers(m):
    """Shared by the SQLite test and the opt-in PostgreSQL test."""
    b = m["dispatch_backlog_gauge"]
    assert b["counts"]["queued"] == 4 and b["counts"]["awaiting_approval"] == 1 and b["counts"]["sending"] == 1
    assert b["oldest_age_s"]["queued"] == 10 * 86400            # the 10-day-old row, outside the window, still a gauge
    assert b["oldest_age_s"]["awaiting_approval"] == 7000
    assert b["oldest_age_s"]["sending"] == 120                  # naive claimed_at treated as UTC
    c = m["dispatch_cohort_outcomes"]
    assert c["counts"]["sent"] == 32 and c["counts"]["failed"] == 2 and c["counts"]["unknown"] == 1
    assert c["counts"]["cancelled"] == 1 and c["counts"]["queued"] == 3      # old queued and the 'until' row excluded
    assert c["accepted_n"] == 32 + 2 + 1 + 1 + 3 + 1 + 1 and c["in_flight_n"] == 5 and c["terminal_n"] == 36
    assert c["sent_share_of_resolved"] == {"value": round(32 / 35, 4), "numerator": 32, "denominator": 35}
    assert c["unknown_share_of_resolved"]["numerator"] == 1
    lat = m["latency_created_to_sent_proxy"]
    assert lat["n"] == 25 and lat["reported"] and (lat["p50"], lat["p95"], lat["max"]) == (13, 24, 25)
    assert lat["excluded"] == {"negative_duration": 1, "missing_timestamp": 1}
    ap = m["latency_approved_to_sent_proxy"]
    assert ap["n"] == 5 and ap["reported"] is False and "below the minimum" in ap["reason"]
    inbound = m["inbound_volume"]
    assert inbound["stored_inbound_n"] == 6 and inbound["stored_inbound_per_hour"] == 0.25
    assert inbound["unmatched_inbound_n"] == 3 and inbound["unmatched_share_of_arrivals"]["denominator"] == 9
    u = m["unmatched_inbound_open_gauge"]
    assert u["open_count"] == 2 and u["oldest_age_s"] == 7200
    w = m["worker_health_gauge"]
    assert w["roles"]["dispatch"] == {"unstopped_rows": 1, "freshest_heartbeat_age_s": 30.0}
    assert w["roles"]["inbound"]["freshest_heartbeat_age_s"] == 900.0
    assert w["cycle_kinds"]["dispatch"] == {"freshest_cycle_age_s": 45.0, "max_consecutive_unhealthy_cycles": 3}


def test_known_fixture_answers(tmp_path):
    assert_known_answers(_run(_db(tmp_path)))
    assert _run(_db(tmp_path, name="ops2.db"), min_n=5)["latency_approved_to_sent_proxy"]["p50"] == 10


def test_unsupported_measurements_are_reported_not_invented(tmp_path):
    m = _run(_db(tmp_path))
    for key in ("queue_wait_time", "send_retries_per_dispatch", "sent_at_exact_latency",
                "worker_heartbeat_gaps_over_time", "delivery_bounce_rate", "cost_per_completed_workflow"):
        assert m[key]["kind"] == "unsupported" and m[key]["reason"] and m[key]["would_need"]


def test_empty_database_and_empty_window(tmp_path):
    m = _run(_db(tmp_path, populate=False))
    c = m["dispatch_cohort_outcomes"]
    assert c["accepted_n"] == 0 and c["sent_share_of_resolved"]["value"] is None
    assert "zero denominator" in c["sent_share_of_resolved"]["reason"]
    assert m["latency_created_to_sent_proxy"] == {**m["latency_created_to_sent_proxy"], "n": 0, "reported": False}
    assert m["unmatched_inbound_open_gauge"]["open_count"] == 0 and m["unmatched_inbound_open_gauge"]["oldest_age_s"] is None
    assert m["worker_health_gauge"]["roles"] == {}
    # a populated database queried over a window that holds nothing
    far = _run(_db(tmp_path), hours=0.001)
    assert far["dispatch_cohort_outcomes"]["accepted_n"] == 0


def test_percentile_rules():
    assert ops.percentile_nearest_rank([1], 0.95) == 1
    assert ops.percentile_nearest_rank(list(range(1, 101)), 0.95) == 95
    s = ops.summarize_durations([1.0] * 19, 20)
    assert s["reported"] is False and s["n"] == 19
    assert ops.summarize_durations([5.0] * 20, 20)["p95"] == 5.0
    assert ops.share(1, 0, "x")["value"] is None


def test_window_resolution():
    s, u, n = ops.resolve_window(None, None, 6, "2026-12-01T12:00:00Z")
    assert (u - s).total_seconds() == 6 * 3600 and u == n
    with pytest.raises(ValueError):
        ops.resolve_window("2026-12-02T00:00:00Z", "2026-12-01T00:00:00Z", 24, None)


def test_connection_is_read_only_and_file_untouched(tmp_path):
    path = _db(tmp_path)
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    eng, info = ops.open_readonly_engine(f"sqlite:///{path}")
    assert info["dialect"] == "sqlite"
    with ops.begin_readonly(eng) as conn:
        with pytest.raises(Exception):
            conn.execute(text("DELETE FROM external_dispatches"))
    with ops.begin_readonly(eng) as conn:
        with pytest.raises(Exception):
            conn.execute(text("CREATE TABLE t (x int)"))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before


def test_refusals(tmp_path):
    with pytest.raises(ValueError, match="file path"):
        ops.open_readonly_engine("sqlite://")
    with pytest.raises(ValueError, match="does not exist"):
        ops.open_readonly_engine(f"sqlite:///{tmp_path}/missing.db")
    with pytest.raises(ValueError, match="non-loopback"):
        ops.open_readonly_engine("postgresql://u:p@db.example.invalid:5432/x")
    with pytest.raises(ValueError, match="unsupported"):
        ops.open_readonly_engine("mysql://u:p@127.0.0.1/x")


def test_cli_writes_reports_without_customer_text(tmp_path, monkeypatch, capsys):
    path = _db(tmp_path)
    monkeypatch.setenv("OPS_DB_URL", f"sqlite:///{path}")
    out = tmp_path / "out"
    rc = ops.main(["--now", "2026-12-01T12:00:00Z", "--window-hours", "24", "--out-dir", str(out)])
    assert rc == 0
    js = (out / "ops_report.json").read_text()
    md = (out / "ops_report.md").read_text()
    assert fx.CANARY not in js and fx.CANARY not in md and str(path) not in js and str(path) not in md
    assert json.loads(js)["run_status"] == "complete"
    assert "Notes to fill in by hand" in md
    monkeypatch.delenv("OPS_DB_URL")
    assert ops.main(["--out-dir", str(out)]) == 2


def test_postgres_uses_the_validated_target(monkeypatch):
    for key in ("PGHOSTADDR", "PGSERVICE"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("PGHOST", "db.example.invalid")
    with pytest.raises(ValueError, match="non-loopback"):
        ops.open_readonly_engine("postgresql:///metrics")
    with pytest.raises(ValueError, match="only once"):
        ops.open_readonly_engine("postgresql://127.0.0.1/metrics?host=db.example.invalid")
    # Inspect the arguments sent to SQLAlchemy; no connection is opened.
    monkeypatch.setattr(ops, "create_engine", lambda url, connect_args: connect_args)
    args, info = ops.open_readonly_engine("postgresql:///metrics", allow_remote=True)
    assert args["host"] == "db.example.invalid" and "REMOTE" in info["target"]
    args, info = ops.open_readonly_engine("postgresql:///metrics?host=/var/run/postgresql")
    assert args["host"] == "/var/run/postgresql" and info["target"] == "local"
    args, info = ops.open_readonly_engine("postgresql://127.0.0.1/metrics")
    assert args["host"] == "127.0.0.1" and info["target"] == "local"


@pytest.mark.parametrize("key", ["PGHOSTADDR", "PGSERVICE"])
def test_postgres_refuses_indirect_routing(monkeypatch, key):
    monkeypatch.setenv(key, "fixture")
    with pytest.raises(ValueError, match="unsupported"):
        ops.open_readonly_engine("postgresql://127.0.0.1/metrics")


def test_resolved_arrivals_belong_to_first_seen_window(tmp_path):
    path = _db(tmp_path, populate=False)
    eng = create_engine(f"sqlite:///{path}")
    when = fx.SINCE + ops.timedelta(hours=1)
    with eng.begin() as conn:
        for identity, arrival in [("current", when), ("previous", fx.SINCE - ops.timedelta(hours=1))]:
            fx.put(conn, "unmatched_inbound_messages", mailbox_id=1, message_id_header=identity,
                   created_at=arrival, resolved_at=when)
            fx.put(conn, "messages", direction="inbound", mailbox_id=1, message_id_header=identity, created_at=when)
    metric = _run(path)["inbound_volume"]
    assert metric["stored_inbound_n"] == 2
    assert metric["unmatched_share_of_arrivals"] == {"numerator": 1, "denominator": 1, "value": 1.0}
    with eng.begin() as conn:
        fx.put(conn, "messages", direction="inbound", mailbox_id=2, message_id_header="current", created_at=when)
    eng.dispose()
    assert _run(path)["inbound_volume"]["unmatched_share_of_arrivals"]["denominator"] == 2
