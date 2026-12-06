"""
Contact-level send eligibility for integration-managed dispatches. LLM-free and sender-free.

The suppression LIST (mailer_agent/suppression.py) is checked separately and first. This module reads the
contact itself, and answers two different questions:

* durably suppressed -- ``contacts.status == suppressed``. Permanent; no list entry needed.
* inbound review pending -- classification of a reply from this contact failed
  (``messages.classification_success`` is false) and nobody has reviewed it. NOT an unsubscribe: nothing is
  added to the list, and POST /contacts/{id}/resume ends the hold.

New holds and operator acknowledgements are persisted on the contact. A NULL marker
uses the previous status/history rules for data written before migration 014.
"""

from __future__ import annotations

from sqlalchemy import case, select
from sqlalchemy.orm import Session

from mailer_agent.models import Contact, ContactStatus, Message, MessageDirection

CONTACT_SUPPRESSED = "suppressed: contact is marked suppressed; not sent"
INBOUND_REVIEW_PENDING = "inbound_review_pending: a reply that could not be classified awaits review; not sent"

_NOT_REACHABLE_BY_RESUME = frozenset(
    s.value
    for s in (
        ContactStatus.NEW,
        ContactStatus.REPLIED,
        ContactStatus.ENGAGED,
        ContactStatus.EVALUATING,
        ContactStatus.MEETING_REQUESTED,
        ContactStatus.MEETING_SCHEDULED,
        ContactStatus.NEGOTIATING,
    )
)


def contact_send_block(db: Session, contact_id: int) -> str | None:
    """The fixed, content-free reason this contact must not be sent to now, or None.

    One SELECT, so the contact's status and its inbound messages come from the same snapshot even when an
    inbound transaction commits concurrently. ``contact_id`` must already be tenant-checked by the caller;
    nothing here looks at any other contact.
    """
    inbound = select(Message.classification_success).where(
        Message.contact_id == Contact.id,
        Message.direction == MessageDirection.INBOUND.value,
    ).correlate(Contact)
    latest = inbound.order_by(Message.id.desc()).limit(1).scalar_subquery()
    pending = case(
        (Contact.inbound_review_pending.is_not(None), Contact.inbound_review_pending),
        (Contact.status == ContactStatus.NEEDS_REVIEW.value,
         inbound.where(Message.classification_success.is_(False)).exists()),
        (Contact.status.in_(_NOT_REACHABLE_BY_RESUME), latest.is_(False)),
        else_=False,
    )
    row = db.execute(select(Contact.status, pending).where(Contact.id == contact_id)).one_or_none()
    if row is None:
        return None
    if row[0] == ContactStatus.SUPPRESSED.value:
        return CONTACT_SUPPRESSED
    return INBOUND_REVIEW_PENDING if row[1] else None
