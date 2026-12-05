"""Opt-in PostgreSQL run of the same fixture. Deselected by default (integration + postgres markers).

    OPS_MEASURE_PG_ADMIN_URL=postgresql://postgres:<pw>@127.0.0.1:<port>/postgres \\
        python -m pytest -o addopts="" tests/test_c95_ops_measure_postgres.py -v

It creates a throw-away database on that server, loads the synthetic fixture, runs the measurements through the
read-only engine, then drops the database. Point it at a disposable local PostgreSQL only.
"""

import os
import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from tests import c95_ops_fixture as fx
from tests.test_c95_ops_measure import assert_known_answers, ops

ADMIN = os.environ.get("OPS_MEASURE_PG_ADMIN_URL")
pytestmark = [pytest.mark.integration, pytest.mark.postgres,
              pytest.mark.skipif(not ADMIN, reason="set OPS_MEASURE_PG_ADMIN_URL to a disposable local PostgreSQL")]


@pytest.fixture()
def pg_db():
    name = "ops_measure_" + uuid.uuid4().hex[:10]
    admin = create_engine(make_url(ADMIN).set(drivername="postgresql+psycopg2"), isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(text(f'CREATE DATABASE "{name}"'))
    url = make_url(ADMIN).set(database=name)
    eng = create_engine(url.set(drivername="postgresql+psycopg2"))
    fx.make_schema(eng)
    with eng.begin() as conn:
        fx.load_known(conn)
    eng.dispose()
    yield url.render_as_string(hide_password=False)
    with admin.connect() as c:
        c.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
    admin.dispose()


def test_postgres_known_answers_and_read_only(pg_db):
    eng, info = ops.open_readonly_engine(pg_db)
    assert info["dialect"] == "postgresql"
    args = type("A", (), {"min_n": 20, "max_rows": 200000, "stuck_after_s": 300})()
    with ops.begin_readonly(eng) as conn:
        assert conn.execute(text("SHOW transaction_read_only")).scalar() == "on"
        res = ops.collect(conn, fx.FIXED_NOW, fx.FIXED_NOW - ops.timedelta(hours=24), fx.FIXED_NOW, args)
    assert_known_answers({m["id"]: m for m in res})
    with ops.begin_readonly(eng) as conn:
        with pytest.raises(Exception, match="read-only"):
            conn.execute(text("DELETE FROM external_dispatches"))
    with ops.begin_readonly(eng) as conn:
        n = conn.execute(text("SELECT count(*) FROM external_dispatches")).scalar()
    assert n == 44
