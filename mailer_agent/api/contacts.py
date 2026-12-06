"""
Contact management endpoints.

Multi-tenancy: contact access is validated through campaign ownership —
a contact belongs to the calling org if and only if its campaign does.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from mailer_agent.api.deps import get_current_org_id, require_api_key
from mailer_agent.db import get_db
from mailer_agent.followup.engine import send_followup_if_due
from mailer_agent.models import Campaign, Contact, contact_is_integration_managed
from mailer_agent.schemas import ContactOut, ThreadOut
from mailer_agent.send_eligibility import INBOUND_REVIEW_PENDING, contact_send_block
from mailer_agent.state_machine import (
    PRESERVE_STATUS_ON_REVIEW, StateTransitionEvent, can_send_followup, transition_contact_state,
)
from mailer_agent.utils.datetime_utils import utcnow

router = APIRouter(
    prefix="/contacts",
    tags=["contacts"],
    dependencies=[Depends(require_api_key)],
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_contact_or_404(db: Session, contact_id: int, org_id: str) -> Contact:
    """
    Fetch contact and verify it belongs to the calling org (via campaign ownership).
    Returns 404 regardless of whether the id exists or belongs to another org,
    so org boundaries are not discoverable via error codes.
    """
    contact = (
        db.query(Contact)
        .join(Campaign, Contact.campaign_id == Campaign.id)
        .filter(Contact.id == contact_id, Campaign.organization_id == org_id)
        .first()
    )
    if not contact:
        raise HTTPException(status_code=404, detail="Contact not found")
    return contact


def _lock_for_status_change(db: Session, contact: Contact) -> None:
    """Re-read an integration-managed contact under a row lock, so a manual change waits for an inbound
    transaction that is writing a review hold and then sees it, instead of overwriting it."""
    if contact_is_integration_managed(contact):
        db.refresh(contact, with_for_update={"key_share": True})


def _inbound_review_pending(db: Session, contact: Contact) -> bool:
    return contact_is_integration_managed(contact) and contact_send_block(db, contact.id) == INBOUND_REVIEW_PENDING


def _refuse_while_review_pending(db: Session, contact: Contact) -> None:
    """Pause and mark-won both leave needs_review, which would silently end the send hold. Neither is a
    review of the reply, so only resume may end it."""
    if _inbound_review_pending(db, contact):
        raise HTTPException(
            status_code=409,
            detail="A reply that could not be classified awaits review for this contact; read the thread, then resume.",
        )


# ---------------------------------------------------------------------------
# Read endpoints
# ---------------------------------------------------------------------------


@router.get("/{contact_id}", response_model=ContactOut)
def get_contact(
    contact_id: int,
    org_id: str = Depends(get_current_org_id),
    db: Session = Depends(get_db),
):
    return _get_contact_or_404(db, contact_id, org_id)


@router.get("/{contact_id}/thread", response_model=ThreadOut)
def get_thread(
    contact_id: int,
    org_id: str = Depends(get_current_org_id),
    db: Session = Depends(get_db),
):
    contact = _get_contact_or_404(db, contact_id, org_id)
    return ThreadOut(contact=contact, messages=contact.messages)


# ---------------------------------------------------------------------------
# Lifecycle actions
# ---------------------------------------------------------------------------


@router.post("/{contact_id}/pause", response_model=ContactOut)
def pause_contact(
    contact_id: int,
    org_id: str = Depends(get_current_org_id),
    db: Session = Depends(get_db),
):
    """Manually pause the sequence for a contact (uses state machine)."""
    contact = _get_contact_or_404(db, contact_id, org_id)
    _lock_for_status_change(db, contact)
    _refuse_while_review_pending(db, contact)

    success = transition_contact_state(
        contact,
        StateTransitionEvent.MANUAL_PAUSE,
        reason="User paused via API",
    )
    if not success:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Cannot pause contact in state {contact.status}. "
                "Only NEW or ACTIVE contacts can be paused."
            ),
        )

    contact.next_action_at = None
    db.commit()
    db.refresh(contact)
    return contact


@router.post("/{contact_id}/resume", response_model=ContactOut)
def resume_contact(
    contact_id: int,
    org_id: str = Depends(get_current_org_id),
    db: Session = Depends(get_db),
    review_only: bool = False,
):
    """Manually resume the sequence for a contact (uses state machine).

    For an integration-managed contact this is also the operator's "I have read the unclassified reply"
    decision that ends the send hold. It never removes a suppression-list entry, and a suppressed contact
    has no way back. It does not re-send anything: a dispatch refused while held stays failed.
    """
    contact = _get_contact_or_404(db, contact_id, org_id)
    _lock_for_status_change(db, contact)
    pending = _inbound_review_pending(db, contact)
    if review_only and not pending:
        # A repeated review acknowledgement must not become a request to reopen a sequence.
        return contact
    if pending:
        contact.inbound_review_pending = False
        if contact.status in PRESERVE_STATUS_ON_REVIEW:
            db.commit()
            db.refresh(contact)
            return contact
        # A hold derived on a row from an earlier release may sit on a state with no resume edge.
        transition_contact_state(contact, StateTransitionEvent.INBOUND_UNCLASSIFIED, reason="Review on resume")

    success = transition_contact_state(
        contact,
        StateTransitionEvent.MANUAL_RESUME,
        reason="User resumed via API",
    )
    if not success:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Cannot resume contact in state {contact.status}. "
                "Only PAUSED, NEEDS_REVIEW, or SEQUENCE_COMPLETE contacts can be resumed."
            ),
        )

    db.commit()
    db.refresh(contact)
    return contact


@router.post("/{contact_id}/force-followup")
def force_followup(
    contact_id: int,
    org_id: str = Depends(get_current_org_id),
    db: Session = Depends(get_db),
):
    """
    Bypass the schedule and send the next follow-up right now (manual override).
    Still respects state machine rules — won't send if contact is not in a
    sendable state.
    """
    contact = _get_contact_or_404(db, contact_id, org_id)

    # A manual override must not bypass LeadBoost's authorization boundary:
    # an integration-managed contact is only ever messaged via an authorized
    # ExternalDispatch. Rejected before next_action_at is touched or anything
    # is sent.
    if contact_is_integration_managed(contact):
        raise HTTPException(
            status_code=409,
            detail=(
                "This contact is managed by an external integration; follow-ups "
                "cannot be forced through the native API."
            ),
        )

    if not can_send_followup(contact):
        raise HTTPException(
            status_code=400,
            detail=(
                f"Cannot force follow-up for contact in state {contact.status}. "
                "Contact must be ACTIVE to send follow-ups."
            ),
        )

    contact.next_action_at = utcnow()
    db.commit()

    result = send_followup_if_due(db, contact)
    db.commit()
    return result or {"action": "not_due_or_not_active"}


@router.post("/{contact_id}/mark-won", response_model=ContactOut)
def mark_won(
    contact_id: int,
    org_id: str = Depends(get_current_org_id),
    db: Session = Depends(get_db),
):
    """Mark a deal as closed-won (uses state machine)."""
    contact = _get_contact_or_404(db, contact_id, org_id)
    _lock_for_status_change(db, contact)
    _refuse_while_review_pending(db, contact)

    success = transition_contact_state(
        contact,
        StateTransitionEvent.MANUAL_WON,
        reason="User marked won via API",
    )
    if not success:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Cannot mark contact as won from state {contact.status}. "
                "Contact must be in an active sales state."
            ),
        )

    contact.next_action_at = None
    db.commit()
    db.refresh(contact)
    return contact
