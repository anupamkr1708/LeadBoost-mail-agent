"""Add the tri-state managed inbound review marker. Existing rows retain legacy inference."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import inspect, text

from mailer_agent.db import session_scope


def migrate(db, *, downgrade=False):
    columns = inspect(db.connection()).get_columns("contacts")
    exists = any(column["name"] == "inbound_review_pending" for column in columns)
    if downgrade and exists:
        # Keep the check and DDL atomic with respect to new holds and acknowledgements.
        if db.get_bind().dialect.name == "postgresql":
            db.execute(text("LOCK TABLE contacts IN ACCESS EXCLUSIVE MODE"))
        recorded = db.execute(text(
            "SELECT 1 FROM contacts WHERE inbound_review_pending IS NOT NULL LIMIT 1"
        )).first()
        if recorded:
            raise RuntimeError("Downgrade would discard recorded inbound review decisions")
        db.execute(text("ALTER TABLE contacts DROP COLUMN inbound_review_pending"))
    elif not downgrade and not exists:
        db.execute(text("ALTER TABLE contacts ADD COLUMN inbound_review_pending BOOLEAN"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--downgrade", action="store_true")
    with session_scope() as session:
        migrate(session, downgrade=parser.parse_args().downgrade)
