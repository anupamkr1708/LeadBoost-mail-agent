"""
Relationship state machine for B2B sales contacts.

Manages legal state transitions based on events and semantic analysis.
Prevents invalid transitions and enforces business rules.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from mailer_agent.models import Contact, ContactStatus
from mailer_agent.semantic_models import IntentType, SemanticIntent
from mailer_agent.utils.datetime_utils import utcnow

logger = logging.getLogger("mailer_agent.state_machine")


class StateTransitionEvent(str, Enum):
    """Events that can trigger state transitions."""
    INITIAL_SENT = "initial_sent"
    FOLLOWUP_SENT = "followup_sent"
    REPLY_RECEIVED = "reply_received"
    POSITIVE_INTEREST = "positive_interest"
    MEETING_REQUESTED = "meeting_requested"
    MEETING_CONFIRMED = "meeting_confirmed"
    PRICING_DISCUSSED = "pricing_discussed"
    OBJECTION_RAISED = "objection_raised"
    NOT_INTERESTED = "not_interested"
    UNSUBSCRIBED = "unsubscribed"
    OUT_OF_OFFICE = "out_of_office"
    SEQUENCE_EXHAUSTED = "sequence_exhausted"
    MANUAL_PAUSE = "manual_pause"
    MANUAL_RESUME = "manual_resume"
    MANUAL_WON = "manual_won"
    MANUAL_LOST = "manual_lost"
    NEEDS_HUMAN = "needs_human"
    # An inbound reply on an integration-managed contact could not be classified (see send_eligibility.py).
    INBOUND_UNCLASSIFIED = "inbound_unclassified"


# Valid state transitions map: current_state -> {event -> new_state}
STATE_TRANSITIONS: dict[str, dict[StateTransitionEvent, str]] = {
    ContactStatus.NEW.value: {
        StateTransitionEvent.INITIAL_SENT: ContactStatus.ACTIVE.value,
        StateTransitionEvent.MANUAL_PAUSE: ContactStatus.PAUSED.value,
        # Outbound draft held for human review before anything was sent
        # (grounding hold, or ambiguous initial send outcome).
        StateTransitionEvent.NEEDS_HUMAN: ContactStatus.NEEDS_REVIEW.value,
    },
    
    ContactStatus.ACTIVE.value: {
        StateTransitionEvent.FOLLOWUP_SENT: ContactStatus.ACTIVE.value,  # Stay active
        StateTransitionEvent.REPLY_RECEIVED: ContactStatus.REPLIED.value,
        StateTransitionEvent.SEQUENCE_EXHAUSTED: ContactStatus.SEQUENCE_COMPLETE.value,
        StateTransitionEvent.MANUAL_PAUSE: ContactStatus.PAUSED.value,
        StateTransitionEvent.MANUAL_WON: ContactStatus.CLOSED_WON.value,
        StateTransitionEvent.MANUAL_LOST: ContactStatus.CLOSED_LOST.value,
        # Follow-up draft held for human review (grounding hold, or
        # ambiguous follow-up send outcome).
        StateTransitionEvent.NEEDS_HUMAN: ContactStatus.NEEDS_REVIEW.value,
    },
    
    ContactStatus.REPLIED.value: {
        StateTransitionEvent.POSITIVE_INTEREST: ContactStatus.ENGAGED.value,
        StateTransitionEvent.MEETING_REQUESTED: ContactStatus.MEETING_REQUESTED.value,
        StateTransitionEvent.OBJECTION_RAISED: ContactStatus.ENGAGED.value,  # Still engaged
        StateTransitionEvent.NOT_INTERESTED: ContactStatus.CLOSED_LOST.value,
        StateTransitionEvent.UNSUBSCRIBED: ContactStatus.SUPPRESSED.value,
        StateTransitionEvent.OUT_OF_OFFICE: ContactStatus.ACTIVE.value,  # Back to active
        StateTransitionEvent.NEEDS_HUMAN: ContactStatus.NEEDS_REVIEW.value,
        StateTransitionEvent.FOLLOWUP_SENT: ContactStatus.ACTIVE.value,
    },
    
    ContactStatus.ENGAGED.value: {
        StateTransitionEvent.REPLY_RECEIVED: ContactStatus.REPLIED.value,
        StateTransitionEvent.MEETING_REQUESTED: ContactStatus.MEETING_REQUESTED.value,
        StateTransitionEvent.PRICING_DISCUSSED: ContactStatus.EVALUATING.value,
        StateTransitionEvent.NOT_INTERESTED: ContactStatus.CLOSED_LOST.value,
        StateTransitionEvent.UNSUBSCRIBED: ContactStatus.SUPPRESSED.value,
        StateTransitionEvent.OBJECTION_RAISED: ContactStatus.ENGAGED.value,  # Stay engaged
        StateTransitionEvent.MANUAL_WON: ContactStatus.CLOSED_WON.value,
        StateTransitionEvent.MANUAL_LOST: ContactStatus.CLOSED_LOST.value,
    },
    
    ContactStatus.EVALUATING.value: {
        StateTransitionEvent.REPLY_RECEIVED: ContactStatus.REPLIED.value,
        StateTransitionEvent.MEETING_REQUESTED: ContactStatus.MEETING_REQUESTED.value,
        StateTransitionEvent.POSITIVE_INTEREST: ContactStatus.NEGOTIATING.value,
        StateTransitionEvent.NOT_INTERESTED: ContactStatus.CLOSED_LOST.value,
        StateTransitionEvent.UNSUBSCRIBED: ContactStatus.SUPPRESSED.value,
        StateTransitionEvent.MANUAL_WON: ContactStatus.CLOSED_WON.value,
        StateTransitionEvent.MANUAL_LOST: ContactStatus.CLOSED_LOST.value,
    },
    
    ContactStatus.MEETING_REQUESTED.value: {
        StateTransitionEvent.MEETING_CONFIRMED: ContactStatus.MEETING_SCHEDULED.value,
        StateTransitionEvent.REPLY_RECEIVED: ContactStatus.REPLIED.value,
        StateTransitionEvent.NOT_INTERESTED: ContactStatus.CLOSED_LOST.value,
        StateTransitionEvent.UNSUBSCRIBED: ContactStatus.SUPPRESSED.value,
        StateTransitionEvent.NEEDS_HUMAN: ContactStatus.NEEDS_REVIEW.value,
    },
    
    ContactStatus.MEETING_SCHEDULED.value: {
        StateTransitionEvent.POSITIVE_INTEREST: ContactStatus.NEGOTIATING.value,
        StateTransitionEvent.NOT_INTERESTED: ContactStatus.CLOSED_LOST.value,
        StateTransitionEvent.MANUAL_WON: ContactStatus.CLOSED_WON.value,
        StateTransitionEvent.MANUAL_LOST: ContactStatus.CLOSED_LOST.value,
    },
    
    ContactStatus.NEGOTIATING.value: {
        StateTransitionEvent.REPLY_RECEIVED: ContactStatus.REPLIED.value,
        StateTransitionEvent.MANUAL_WON: ContactStatus.CLOSED_WON.value,
        StateTransitionEvent.MANUAL_LOST: ContactStatus.CLOSED_LOST.value,
        StateTransitionEvent.NOT_INTERESTED: ContactStatus.CLOSED_LOST.value,
    },
    
    ContactStatus.NURTURE.value: {
        StateTransitionEvent.REPLY_RECEIVED: ContactStatus.REPLIED.value,
        StateTransitionEvent.POSITIVE_INTEREST: ContactStatus.ENGAGED.value,
        StateTransitionEvent.MANUAL_RESUME: ContactStatus.ACTIVE.value,
        StateTransitionEvent.NOT_INTERESTED: ContactStatus.CLOSED_LOST.value,
        StateTransitionEvent.UNSUBSCRIBED: ContactStatus.SUPPRESSED.value,
    },
    
    ContactStatus.SEQUENCE_COMPLETE.value: {
        StateTransitionEvent.REPLY_RECEIVED: ContactStatus.REPLIED.value,
        StateTransitionEvent.MANUAL_RESUME: ContactStatus.ACTIVE.value,
        StateTransitionEvent.MANUAL_WON: ContactStatus.CLOSED_WON.value,
        StateTransitionEvent.MANUAL_LOST: ContactStatus.CLOSED_LOST.value,
    },
    
    ContactStatus.NEEDS_REVIEW.value: {
        StateTransitionEvent.MANUAL_RESUME: ContactStatus.ACTIVE.value,
        StateTransitionEvent.MANUAL_WON: ContactStatus.CLOSED_WON.value,
        StateTransitionEvent.MANUAL_LOST: ContactStatus.CLOSED_LOST.value,
        StateTransitionEvent.MANUAL_PAUSE: ContactStatus.PAUSED.value,
    },
    
    ContactStatus.PAUSED.value: {
        StateTransitionEvent.MANUAL_RESUME: ContactStatus.ACTIVE.value,
        StateTransitionEvent.MANUAL_WON: ContactStatus.CLOSED_WON.value,
        StateTransitionEvent.MANUAL_LOST: ContactStatus.CLOSED_LOST.value,
    },
    
    # Terminal states - very limited transitions
    ContactStatus.CLOSED_WON.value: {},
    ContactStatus.CLOSED_LOST.value: {
        StateTransitionEvent.MANUAL_RESUME: ContactStatus.ACTIVE.value,  # Allow reopening
    },
    ContactStatus.SUPPRESSED.value: {},  # No transitions out - permanent
}


# NEEDS_HUMAN has no edge from several states (e.g. engaged), so it cannot be relied on to hold a contact
# whose reply was never understood. INBOUND_UNCLASSIFIED reaches needs_review from every state except
# suppressed (permanent) and needs_review (already held). Only integration-managed inbound handling emits
# it; native contacts keep exactly the transitions above.
for _status in ContactStatus:
    if _status not in (ContactStatus.SUPPRESSED, ContactStatus.NEEDS_REVIEW):
        STATE_TRANSITIONS.setdefault(_status.value, {})[StateTransitionEvent.INBOUND_UNCLASSIFIED] = (
            ContactStatus.NEEDS_REVIEW.value
        )


class StateTransitionError(Exception):
    """Raised when attempting an invalid state transition."""
    pass


def transition_contact_state(
    contact: Contact,
    event: StateTransitionEvent,
    reason: Optional[str] = None
) -> bool:
    """
    Attempt to transition contact to new state based on event.
    
    Returns True if transition occurred, False if not allowed.
    Raises StateTransitionError if transition is invalid.
    """
    current_state = contact.status
    
    # Check if transition is valid
    valid_transitions = STATE_TRANSITIONS.get(current_state, {})
    
    if event not in valid_transitions:
        # Not a valid transition
        logger.debug(
            f"Invalid transition for contact {contact.id}: "
            f"{current_state} + {event.value} (no valid transition)"
        )
        return False
    
    new_state = valid_transitions[event]
    
    logger.info(
        f"Contact {contact.id} state transition: {current_state} -> {new_state} "
        f"(event: {event.value})"
        + (f", reason: {reason}" if reason else "")
    )
    
    contact.status = new_state
    contact.updated_at = utcnow()
    
    return True


def infer_event_from_semantic_intent(intent: SemanticIntent) -> StateTransitionEvent:
    """
    Map DIRECTLY-communicated intent to a lifecycle event.

    This function used to also infer PRICING_DISCUSSED from
    POSITIVE_INTEREST + buying_stage in (EVALUATING, DECIDING) -- i.e.
    it would decide "this reply is basically about pricing" from a
    *combination* of signals the prospect didn't directly state that
    together. That's semantic interpretation, not lifecycle validation,
    and it doesn't belong here: the state machine's job is to recognize
    which event occurred and check whether that event is a legal
    transition from the current state, not to draw a compound inference
    about what a reply "really means" commercially. That kind of
    reasoning belongs in the planner (policy/next_action.py), which has
    the full context (business objective, known facts, conversation
    history) to do it properly -- this function only has one
    SemanticIntent and no state machine table entry for "maybe."

    Every branch below is now a direct, single-signal mapping: the
    prospect explicitly requested a meeting -> MEETING_REQUESTED; the
    prospect explicitly asked about pricing -> PRICING_DISCUSSED (that
    IS what the intent means, not an inference from it); positive
    interest -> POSITIVE_INTEREST, full stop, regardless of buying
    stage. Ordering below still matters for events that can co-occur in
    one intents list (e.g. unsubscribe should win over a stray
    "interested" misclassification), but no branch here combines two
    different signal types to invent a third meaning.
    """
    # Terminal/critical intents first -- explicit signals that should
    # never be shadowed by a co-occurring, lower-priority one.
    if IntentType.UNSUBSCRIBE in intent.intents:
        return StateTransitionEvent.UNSUBSCRIBED
    
    if IntentType.NOT_INTERESTED in intent.intents:
        return StateTransitionEvent.NOT_INTERESTED
    
    if IntentType.OUT_OF_OFFICE in intent.intents:
        return StateTransitionEvent.OUT_OF_OFFICE
    
    if IntentType.MEETING_REQUEST in intent.intents:
        return StateTransitionEvent.MEETING_REQUESTED
    
    if IntentType.PRICING_REQUEST in intent.intents:
        return StateTransitionEvent.PRICING_DISCUSSED
    
    if IntentType.POSITIVE_INTEREST in intent.intents:
        return StateTransitionEvent.POSITIVE_INTEREST
    
    if IntentType.OBJECTION in intent.intents:
        return StateTransitionEvent.OBJECTION_RAISED
    
    # Default: generic reply received
    return StateTransitionEvent.REPLY_RECEIVED


def should_cancel_scheduled_followup(contact: Contact) -> bool:
    """
    Determine if scheduled follow-up should be cancelled based on current state.
    
    Prevents follow-ups when prospect replied or conversation is active.
    """
    # Cancel follow-up if in these states
    cancel_states = {
        ContactStatus.REPLIED.value,
        ContactStatus.ENGAGED.value,
        ContactStatus.EVALUATING.value,
        ContactStatus.MEETING_REQUESTED.value,
        ContactStatus.MEETING_SCHEDULED.value,
        ContactStatus.NEGOTIATING.value,
        ContactStatus.NEEDS_REVIEW.value,
        ContactStatus.CLOSED_WON.value,
        ContactStatus.CLOSED_LOST.value,
        ContactStatus.SUPPRESSED.value,
        ContactStatus.PAUSED.value,
    }
    
    return contact.status in cancel_states


def can_send_followup(contact: Contact) -> bool:
    """
    Determine if it's safe to send a follow-up to this contact.
    
    Checks both state and timing.
    """
    # Only send follow-ups when ACTIVE
    if contact.status != ContactStatus.ACTIVE.value:
        return False
    
    # Must have next_action_at scheduled
    if not contact.next_action_at:
        return False
    
    # Must be due
    if contact.next_action_at > utcnow():
        return False
    
    return True
