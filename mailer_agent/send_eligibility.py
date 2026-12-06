"""
Contact-level send eligibility for integration-managed dispatches. LLM-free and sender-free.

The suppression LIST (mailer_agent/suppression.py) is checked separately and first. This module reads the
contact itself, and answers two different questions:

* durably suppressed -- ``contacts.status == suppressed``. Permanent; no list entry needed.
* inbound review pending -- classification of a reply from this contact failed
  (``messages.classification_success`` is false) and nobody has reviewed it. NOT an unsubscribe: nothing is
  added to the list, and POST /contacts/{id}/resume ends the hold.

"Pending" is derived from rows that already exist (no schema change):

* status ``needs_review`` and the contact has any failed inbound classification. A later reply does not
  leave needs_review; only an operator does.
* status in ``_NOT_REACHABLE_BY_RESUME`` and classification of the NEWEST inbound message failed. Resume moves a
  contact to ``active``, and each of these states is entered from there only by a newer inbound message, so
  that failure cannot have been resumed. This covers rows written before failures reached needs_review.

An older failure on a contact in any other situation is history, not a hold. For rows written by earlier
releases some of those cases cannot be told apart; see docs/OPTOUT_SUPPRESSION_TRACE.md section 4.
"""

from __future__ import annotations

from sqlalchemy import and_, select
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
    rows = db.execute(
        select(Contact.status, Message.id, Message.classification_success)
        .select_from(Contact)
        .outerjoin(
            Message,
            and_(Message.contact_id == Contact.id, Message.direction == MessageDirection.INBOUND.value),
        )
        .where(Contact.id == contact_id)
        .order_by(Message.id.desc())
    ).all()
    if not rows:
        return None
    status = rows[0][0]
    if status == ContactStatus.SUPPRESSED.value:
        return CONTACT_SUPPRESSED
    # Newest first. False means "classification failed"; NULL means the row was never classified.
    failed = [success is False for _, message_id, success in rows if message_id is not None]
    if status == ContactStatus.NEEDS_REVIEW.value:
        pending = any(failed)
    elif status in _NOT_REACHABLE_BY_RESUME:
        pending = bool(failed) and failed[0]
    else:
        pending = False
    return INBOUND_REVIEW_PENDING if pending else None
