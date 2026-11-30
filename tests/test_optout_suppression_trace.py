"""Opt-out and suppression, traced end to end (issue #20, V6B item B3). NEW TESTS ONLY -- no production change.

Each test drives the REAL code path (the real mailbox-inbound entry point, the real classifier, the real
generation/release/send workers) and pins what actually happens today. They fall in three groups:

  * "guarantee"   -- behaviour that makes an opt-out stick; a regression here is a safety bug.
  * "KNOWN GAP"   -- behaviour that does NOT stop a send although a person asked to stop. These tests pin the
                     CURRENT behaviour so the gap is documented and cannot change silently; when a fix is made
                     (a separate, owner-approved change) the test is flipped, not deleted. See
                     docs/OPTOUT_SUPPRESSION_TRACE.md.
  * "known limit" -- documented, deliberate or accepted behaviour of the suppression list itself.

Nothing here sends mail: SMTP is a recording stand-in and LIVE_SENDING_ENABLED is only switched on inside the
test, on that stand-in, so that the suppression gate (not the live flag) is what is being observed.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from mailer_agent.followup import engine_v2 as engine_v2_module
from mailer_agent.followup.engine import is_suppressed
from mailer_agent.followup.engine_v2 import integrated_engine
from mailer_agent.llm import provider_v2 as pv
from mailer_agent.mail import reply_handler_v2 as rh
from mailer_agent.mail.imap_reader import InboundEmail
from mailer_agent.models import Contact, ContactStatus, Mailbox, Message, SuppressionEntry
from mailer_agent.models import ExternalDispatchState as S
from mailer_agent.semantic import classifier as clf
from mailer_agent.semantic_models import ClassificationFailureReason as Failure
from mailer_agent.semantic_models import IntentType
from mailer_agent.suppression import is_email_suppressed
from mailer_agent.utils.datetime_utils import utcnow
from tests.test_managed_reply_content_approval import (  # noqa: F401  (fixtures + helpers shared on purpose)
    BODY, DRAFTS, KEY, LEAD, ORG_A, ORG_B, REAL_OUT, REQ_URL,
    _accept, _gen, _held, _release, _reply_req, _row, _send, _sender_identity, _world, client, factory, sm, smtp, who,
)

SUPPRESSED_REASON = "suppressed: recipient is on the suppression list; not sent"


# ------------------------------------------------------------------ helpers
def _thread_parent(sm):
    """Give the seeded outbound the Message-ID the world's inbound replies to, so a reply correlates by threading."""
    with sm() as s:
        s.query(Message).filter_by(direction="outbound").first().message_id_header = REAL_OUT
        s.commit()


def _deliver(sm, body, *, auto_submitted=False, sender=LEAD):
    """One inbound message through the real M3 mailbox path (what the IMAP poller calls)."""
    mail = InboundEmail(
        from_email=sender, subject="Re: Hello", body_text=body, message_id="<optout-1@lead.example>",
        in_reply_to=REAL_OUT, references=[REAL_OUT], auto_submitted=auto_submitted,
    )
    with sm() as s:
        mailbox_id = s.query(Mailbox).filter(Mailbox.organization_id == ORG_A).one().id
        result = rh.process_mailbox_inbound(s, mail, mailbox_id=mailbox_id, organization_id=ORG_A)
        s.commit()
    return result


def _suppressions(sm):
    with sm() as s:
        return [(e.email, e.organization_id, e.reason) for e in s.query(SuppressionEntry).all()]


def _contact(sm):
    with sm() as s:
        c = s.query(Contact).filter_by(email=LEAD).one()
        return c.status, c.next_action_at


def _draft_digest(client, key=KEY):
    return client.get(f"{DRAFTS}/{key}").json()["content_sha256"]


def _llm_down(fake_llm):
    fake_llm.queue_error(pv.LLMProviderError("provider down (test)", Failure.PROVIDER_UNAVAILABLE))


# ------------------------------------------------------------------ guarantees
def test_unsubscribe_reply_suppresses_with_no_llm_call_and_blocks_an_already_held_managed_draft(
    sm, client, fake_llm, factory, smtp
):
    """Draft generated and HELD, then the prospect writes 'unsubscribe', then the owner approves the held draft:
    the approval is accepted (the Mailer does not look at suppression at release) but the worker refuses it at
    the final gate and SMTP is never reached."""
    _, draft = _held(sm, client, fake_llm, factory)
    _thread_parent(sm)
    llm_calls_before = fake_llm.call_count

    result = _deliver(sm, "Please unsubscribe me from your list.")

    assert result["action"] == "suppressed" and result["primary_intent"] == "unsubscribe"
    assert fake_llm.call_count == llm_calls_before                       # the keyword floor needs no LLM
    assert _suppressions(sm) == [(LEAD, ORG_A, "unsubscribed")]
    assert _row(sm)["state"] == S.AWAITING_APPROVAL.value                # the held draft is NOT auto-cancelled

    assert _release(client, digest=draft["content_sha256"]).status_code == 200
    res = _send(factory)
    assert (res.outcome, res.smtp_attempted) == ("failed", False)
    assert res.reason == SUPPRESSED_REASON
    row = _row(sm)
    assert row["state"] == S.FAILED.value and row["error"] == SUPPRESSED_REASON
    assert smtp.calls == []


def test_prior_suppression_is_enforced_at_send_not_at_acceptance(sm, client, fake_llm, factory, smtp):
    """A suppressed address can still be ACCEPTED, drafted (an LLM call is spent), shown and approved; only the
    worker stops it. Pinned so nobody assumes an earlier gate exists. No mail is sent."""
    ref = _world(sm)
    with sm() as s:
        s.add(SuppressionEntry(email=LEAD, organization_id=ORG_A, reason="manual"))
        s.commit()
    _accept(client, fake_llm, ref)
    assert _gen(factory).outcome == "generated" and fake_llm.call_count == 1
    assert _release(client, digest=_draft_digest(client)).status_code == 200
    res = _send(factory)
    assert (res.outcome, res.smtp_attempted, res.reason) == ("failed", False, SUPPRESSED_REASON)
    assert smtp.calls == []


@pytest.mark.parametrize("phrase", [
    "unsubscribe", "remove me", "stop emailing", "opt out", "opt-out", "take me off", "do not contact",
])
def test_every_keyword_in_the_floor_is_an_unsubscribe_without_any_llm(fake_llm, phrase):
    for body in (f"Hi, {phrase} please.", f"HI, {phrase.upper()} PLEASE."):
        out = clf.classify_prospect_reply(
            campaign=SimpleNamespace(), contact=SimpleNamespace(id=1), inbound_body=body, conversation_context="",
        )
        assert out.success and IntentType.UNSUBSCRIBE in out.semantic_intent.intents
    assert fake_llm.call_count == 0


def test_the_keyword_floor_outranks_the_auto_submitted_signal(fake_llm):
    """An autoresponder whose text contains 'unsubscribe' (newsletter footers do) is treated as an opt-out:
    the safe direction (over-suppression), pinned so the order of the two deterministic checks is deliberate."""
    out = clf.classify_prospect_reply(
        campaign=SimpleNamespace(), contact=SimpleNamespace(id=1),
        inbound_body="I am away. Click here to unsubscribe from our newsletter.", conversation_context="",
        auto_submitted=True,
    )
    assert IntentType.UNSUBSCRIBE in out.semantic_intent.intents and fake_llm.call_count == 0


# ------------------------------------------------------------------ native paths (no test covered these before)
def _native_contact(sm, *, status):
    from tests.test_leadboost_native_isolation import _native
    with sm() as s:
        _, k = _native(s, status=status, next_action_at=utcnow(), email="native@example.com")
        k.last_outbound_at = utcnow().replace(year=utcnow().year - 1)
        s.add(SuppressionEntry(email="native@example.com", organization_id=None, reason="unsubscribed"))
        s.commit()
        return k.id


def test_native_initial_outreach_never_sends_to_a_suppressed_address(sm, fake_llm, monkeypatch):
    sent = []
    monkeypatch.setattr(engine_v2_module, "send_email", lambda **kw: sent.append(kw))
    cid = _native_contact(sm, status=ContactStatus.NEW.value)
    with sm() as s:
        out = integrated_engine.send_initial_outreach(s, s.get(Contact, cid))
        s.commit()
        # Observed (not a send risk): the state machine has no NEW -> suppressed transition, so the contact stays
        # `new` with its due next_action_at and the scheduler will pick it up again each cycle and skip it again.
        assert s.get(Contact, cid).status == ContactStatus.NEW.value
    assert out == {"contact_id": cid, "action": "skipped_suppressed"}
    assert sent == [] and fake_llm.call_count == 0


def test_native_followup_never_sends_to_a_suppressed_address(sm, fake_llm, monkeypatch):
    sent = []
    monkeypatch.setattr(engine_v2_module, "send_email", lambda **kw: sent.append(kw))
    # SQLite hands back naive datetimes, which the real due-date comparison cannot mix with an aware "now"
    # (PostgreSQL does not); the due-ness check is not what is under test, the suppression check after it is.
    monkeypatch.setattr(integrated_engine.scheduler, "should_send_followup_now", lambda c: (True, "due (test)"))
    monkeypatch.setattr(engine_v2_module, "can_send_followup", lambda c: True)
    cid = _native_contact(sm, status=ContactStatus.ACTIVE.value)
    with sm() as s:
        out = integrated_engine.send_followup_if_due(s, s.get(Contact, cid))
        s.commit()
        c = s.get(Contact, cid)
        # Observed: no further follow-up is scheduled (next_action_at cleared); the status itself is left as it was.
        assert c.next_action_at is None and c.status == ContactStatus.ACTIVE.value
    assert out == {"contact_id": cid, "action": "skipped_suppressed"}
    assert sent == [] and fake_llm.call_count == 0


# ------------------------------------------------------------------ KNOWN GAPS (current behaviour, pinned)
def test_known_gap_a_clear_optout_outside_the_keyword_floor_is_not_suppressed_when_the_llm_is_down(
    sm, client, fake_llm, factory, smtp
):
    """KNOWN GAP (reported in docs/OPTOUT_SUPPRESSION_TRACE.md, not fixed: it needs a production change that is the
    owner's decision). 'Please stop contacting me.' is not one of the 7 floor phrases. If the LLM fails (or is not
    configured) the reply is routed to human review and NOTHING is suppressed -- and the Mailer then accepts,
    drafts, releases and SENDS a managed reply to that person. The C9.5 human approval is the only barrier left.
    When a fix lands, flip the assertions marked FLIP."""
    ref = _world(sm)
    _thread_parent(sm)
    _llm_down(fake_llm)

    result = _deliver(sm, "Please stop contacting me.")

    assert result["action"] == "needs_review_classification_failed"
    assert _suppressions(sm) == []                                            # FLIP: expect one entry
    assert _contact(sm)[0] == ContactStatus.NEEDS_REVIEW.value

    _accept(client, fake_llm, ref)
    assert _gen(factory).outcome == "generated"
    assert _release(client, digest=_draft_digest(client)).status_code == 200
    res = _send(factory)
    assert (res.outcome, res.smtp_attempted) == ("sent", True)               # FLIP: expect failed / not attempted
    assert len(smtp.calls) == 1 and smtp.calls[0]["to_email"] == LEAD


def test_known_gap_nothing_on_the_mailer_stops_a_managed_send_to_a_needs_review_contact(sm, client, fake_llm, factory, smtp):
    """Same root cause as above, shown without the classifier: the send gate reads the suppression LIST only; the
    contact's state (needs_review, suppressed) is not consulted for integration-managed dispatches."""
    ref = _world(sm)
    with sm() as s:
        c = s.query(Contact).filter_by(email=LEAD).one()
        c.status = ContactStatus.SUPPRESSED.value
        s.commit()
    _accept(client, fake_llm, ref)
    assert _gen(factory).outcome == "generated"
    assert _release(client, digest=_draft_digest(client)).status_code == 200
    assert _send(factory).outcome == "sent" and len(smtp.calls) == 1          # FLIP if the gate starts reading contact state


# ------------------------------------------------------------------ known limits of the list itself
def test_known_limit_suppression_match_is_exact_not_case_folded(sm):
    with sm() as s:
        s.add(SuppressionEntry(email="Lead@Example.com", organization_id=ORG_A, reason="manual"))
        s.commit()
        assert is_email_suppressed(s, "Lead@Example.com") is True
        assert is_email_suppressed(s, "lead@example.com") is False           # a differently-cased spelling is NOT blocked
        assert is_suppressed(s, "lead@example.com") is False                  # the native engine helper behaves the same


def test_known_limit_suppression_in_one_org_blocks_every_org(sm):
    """By design (see the existing worker test): the send gate ignores the organisation. Retention/deletion
    implications are in docs/DATA_RETENTION.md."""
    with sm() as s:
        s.add(SuppressionEntry(email=LEAD, organization_id=ORG_B, reason="unsubscribed"))
        s.commit()
        assert is_email_suppressed(s, LEAD) is True
