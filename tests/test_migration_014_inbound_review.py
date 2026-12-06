"""Exercise migration 014 against a pre-marker table with existing rows."""
import importlib.util
from pathlib import Path

import pytest
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session


def test_upgrade_rerun_and_downgrade_preserve_decisions():
    path = Path(__file__).resolve().parents[1] / "migrations" / "014_contact_inbound_review.py"
    spec = importlib.util.spec_from_file_location("migration_014", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with Session(create_engine("sqlite://")) as db:
        db.execute(text("CREATE TABLE contacts (id INTEGER PRIMARY KEY)"))
        db.execute(text("INSERT INTO contacts (id) VALUES (1)"))
        module.migrate(db)
        module.migrate(db)
        assert db.execute(text("SELECT inbound_review_pending FROM contacts")).scalar_one() is None
        module.migrate(db, downgrade=True)
        assert "inbound_review_pending" not in {c["name"] for c in inspect(db.connection()).get_columns("contacts")}
        module.migrate(db)
        for decision in (True, False):
            db.execute(text("UPDATE contacts SET inbound_review_pending=:decision"), {"decision": decision})
            with pytest.raises(RuntimeError, match="discard recorded"):
                module.migrate(db, downgrade=True)
            module.migrate(db)
            assert bool(db.execute(text("SELECT inbound_review_pending FROM contacts")).scalar_one()) == decision
