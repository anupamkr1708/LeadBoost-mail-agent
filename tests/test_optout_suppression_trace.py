"""Opt-out and suppression, traced end to end (issue #20, V6B item B3). Plus the G1/G2 fix regressions.

Each test drives the REAL code path (the real mailbox-inbound entry point, the real classifier, the real
generation/release/send workers). They fall in three groups:

  * "guarantee"   -- behaviour that makes an opt-out stick; a regression here is a safety bug. The two former
                     "KNOWN GAP" tests (G1, G2) are now in this group.
  * "known limit" -- documented, deliberate or accepted behaviour, including the cases that rows written by
                     earlier releases cannot disambiguate. See docs/OPTOUT_SUPPRESSION_TRACE.md.

Nothing here sends mail: SMTP is a recording stand-in and LIVE_SENDING_ENABLED is only switched on inside the
test, on that stand-in, so that the suppression gate (not the live flag) is what is being observed.
"""

from __future__ import annotations

import time

from types import SimpleNamespace

import pytest

from mailer_agent.followup import engine_v2 as engine_v2_module
from mailer_agent.followup.engine import is_suppressed
from mailer_agent.followup.engine_v2 import integrated_engine
from mailer_agent.llm import provider_v2 as pv
from mailer_agent.mail import reply_handler_v2 as rh
from mailer_agent.mail.imap_reader import InboundEmail
from mailer_agent.mail import external_dispatch_worker as w
from mailer_agent.models import Campaign, Contact, ContactStatus, ExternalDispatch, Mailbox, Message, SuppressionEntry
from mailer_agent.models import ExternalDispatchState as S
from mailer_agent.send_eligibility import CONTACT_SUPPRESSED, INBOUND_REVIEW_PENDING, contact_send_block
from mailer_agent.semantic import classifier as clf
from mailer_agent.semantic_models import ClassificationFailureReason as Failure
from mailer_agent.semantic_models import IntentType
from mailer_agent.suppression import is_email_suppressed
from mailer_agent.utils.datetime_utils import utcnow
from tests.dispatch_support import FakeSender, seed_dispatch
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


# ------------------------------------------------------------------ guarantees: formerly KNOWN GAPS (G1, G2)
UNCLEAR = "I would rather you did not write to this address."      # outside every deterministic phrase


def _queue_reply(client, fake_llm, factory, ref, key=KEY):
    """Accept, generate and approve one managed reply; it is left QUEUED for the send worker."""
    _accept(client, fake_llm, ref, key)
    assert _gen(factory).outcome == "generated"
    assert _release(client, key=key, digest=_draft_digest(client, key)).status_code == 200


def _contact_id(sm, email=LEAD, org=ORG_A):
    with sm() as s:
        return (
            s.query(Contact.id).join(Campaign, Contact.campaign_id == Campaign.id)
            .filter(Contact.email == email, Campaign.organization_id == org).scalar()
        )


def _set_status(sm, status):
    with sm() as s:
        s.query(Contact).filter_by(id=_contact_id(sm)).one().status = status.value
        s.commit()


def _assert_refused(res, sm, smtp, reason, key=KEY):
    assert (res.outcome, res.smtp_attempted, res.reason) == ("failed", False, reason)
    row = _row(sm, key)
    assert row["state"] == S.FAILED.value and row["error"] == reason
    assert smtp.calls == []


def test_a_clear_stop_request_suppresses_without_the_llm_and_blocks_the_managed_send(
    sm, client, fake_llm, factory, smtp, monkeypatch
):
    """G1, part 1: 'Please stop contacting me.' while no classification is available."""
    ref = _world(sm)
    _thread_parent(sm)
    with monkeypatch.context() as m:
        m.setattr(pv, "is_llm_available", lambda: False)
        result = _deliver(sm, "Please stop contacting me.")

    assert result["action"] == "suppressed" and fake_llm.call_count == 0
    assert _suppressions(sm) == [(LEAD, ORG_A, "unsubscribed")]
    _queue_reply(client, fake_llm, factory, ref)
    _assert_refused(_send(factory), sm, smtp, SUPPRESSED_REASON)


@pytest.mark.parametrize("body", [
    "Please stop contacting me.", "please stop contacting us", "Stop contacting me!",
    "Hi Sam,\n\nPlease stop contacting me.\n\nJane", "Hi,\r\nPlease stop contacting me.\r\n",
    "Thanks for the note. Kindly stop contacting me again, thank you.",
])
def test_the_clear_stop_request_is_recognised_without_the_llm(body):
    assert clf._check_unsubscribe_keywords(body) is not None


@pytest.mark.parametrize("body", [
    "Please don't stop contacting me.",
    "Do not stop contacting us.",
    "Did you stop contacting us?",
    "Stop contacting me?",
    "Please stop contacting me about pricing and send the security notes instead.",
    "Please stop contacting me on this number; email is fine.",
    "If you stop contacting me I will be sad.",
    "I would never ask you to\nstop contacting me.",
    "Sounds good.\n\n> Please stop contacting me.",
    "Yes, Tuesday works.\n\nOn Mon, Sam wrote:\n> Not the right time? No problem. Stop contacting me.\n",
    "Sure.\n> earlier text.\n>\n> Stop contacting me.\n",
    "We stop contacting leads after five tries.",
    "Can we stop the pilot on Friday?",
    "Please stop by next week.",
])
def test_an_ordinary_reply_containing_stop_is_not_a_permanent_unsubscribe(body):
    assert clf._check_unsubscribe_keywords(body) is None


@pytest.mark.parametrize("start", [
    s for s in ContactStatus if s not in (ContactStatus.SUPPRESSED,)
], ids=lambda s: s.value)
def test_an_unclassified_reply_holds_an_already_approved_managed_draft(
    sm, client, fake_llm, factory, smtp, start
):
    """G1, part 2 (a keyword fix cannot pass this): the reply matches no deterministic phrase and the LLM is
    down, AFTER the draft was approved and queued. Every non-suppressed starting state must be held, including
    those with no NEEDS_HUMAN edge (engaged, evaluating, negotiating, paused, closed_*)."""
    ref = _world(sm)
    _thread_parent(sm)
    _set_status(sm, start)
    _queue_reply(client, fake_llm, factory, ref)
    _llm_down(fake_llm)

    result = _deliver(sm, UNCLEAR)

    assert result["action"] == "needs_review_classification_failed"
    assert _suppressions(sm) == []                                  # awaiting review is NOT an unsubscribe
    preserved = start in (ContactStatus.CLOSED_WON, ContactStatus.CLOSED_LOST, ContactStatus.SEQUENCE_COMPLETE)
    assert _contact(sm)[0] == (start.value if preserved else ContactStatus.NEEDS_REVIEW.value)
    _assert_refused(_send(factory), sm, smtp, INBOUND_REVIEW_PENDING)
    assert _send(factory) is None and smtp.calls == []              # terminal: no retry loop
    if preserved:
        url = f"/contacts/{_contact_id(sm)}/resume?review_only=true"
        reviewed = client.post(url)
        assert reviewed.status_code == 200 and reviewed.json()["status"] == start.value
        assert client.post(url).json()["status"] == start.value
        assert _send(factory) is None and smtp.calls == []
        with sm() as session:
            assert session.get(Contact, _contact_id(sm)).inbound_review_pending is False



def test_missing_provider_holds_ambiguous_managed_reply(sm, client, fake_llm, factory, smtp, monkeypatch):
    ref = _world(sm)
    _thread_parent(sm)
    _queue_reply(client, fake_llm, factory, ref)
    with monkeypatch.context() as m:
        m.setattr(pv, "is_llm_available", lambda: False)
        result = _deliver(sm, UNCLEAR)

    assert (result["action"], result["classification_success"]) == ("needs_review_classification_failed", False)
    assert _suppressions(sm) == []
    _assert_refused(_send(factory), sm, smtp, INBOUND_REVIEW_PENDING)


def test_the_webhook_inbound_path_holds_the_contact_too(sm, client, fake_llm, factory, smtp):
    ref = _world(sm)
    _thread_parent(sm)
    _queue_reply(client, fake_llm, factory, ref)
    _llm_down(fake_llm)
    mail = InboundEmail(from_email=LEAD, subject="Re: Hello", body_text=UNCLEAR,
                        message_id="<hook-1@lead.example>", in_reply_to=REAL_OUT, references=[REAL_OUT])
    with sm() as s:
        rh.process_inbound_email_v2(s, mail, organization_id=ORG_A)
        s.commit()
    _assert_refused(_send(factory), sm, smtp, INBOUND_REVIEW_PENDING)


def test_a_suppressed_contact_with_no_list_entry_is_not_sent(sm, client, fake_llm, factory, smtp):
    """G2: the contact's own status is authoritative even when the list has nothing."""
    ref = _world(sm)
    _queue_reply(client, fake_llm, factory, ref)
    _set_status(sm, ContactStatus.SUPPRESSED)
    assert _suppressions(sm) == []
    _assert_refused(_send(factory), sm, smtp, CONTACT_SUPPRESSED)
    assert client.post(f"/contacts/{_contact_id(sm)}/resume").status_code == 400
    assert _contact(sm)[0] == ContactStatus.SUPPRESSED.value


def test_needs_review_without_an_unclassified_reply_is_not_broadened_into_a_hold(sm, client, fake_llm, factory, smtp):
    ref = _world(sm)
    _set_status(sm, ContactStatus.NEEDS_REVIEW)
    _queue_reply(client, fake_llm, factory, ref)
    assert _send(factory).outcome == "sent" and len(smtp.calls) == 1


# ------------------------------------------------------------------ guarantees: review, resume, isolation
def _held_by_failure(sm, client, fake_llm):
    ref = _world(sm)
    _thread_parent(sm)
    _llm_down(fake_llm)
    assert _deliver(sm, UNCLEAR)["action"] == "needs_review_classification_failed"
    return ref


def test_resume_ends_the_hold_without_resending_and_a_new_approved_reply_sends_exactly_once(
    sm, client, fake_llm, factory, smtp
):
    ref = _held_by_failure(sm, client, fake_llm)
    _queue_reply(client, fake_llm, factory, ref)
    _assert_refused(_send(factory), sm, smtp, INBOUND_REVIEW_PENDING)

    assert client.post(f"/contacts/{_contact_id(sm)}/resume").json()["status"] == ContactStatus.ACTIVE.value
    assert _send(factory) is None and smtp.calls == []              # the refused dispatch is not revived
    assert _row(sm)["state"] == S.FAILED.value

    _queue_reply(client, fake_llm, factory, ref, key="reply-2")              # a NEW, explicitly approved operation
    assert _deliver(sm, UNCLEAR)["action"] == "skipped_duplicate"   # re-offered mail does not re-open review
    digest = _draft_digest(client, "reply-2")
    assert _release(client, key="reply-2", digest=digest).status_code == 200          # replayed release
    res = _send(factory)
    assert (res.outcome, res.smtp_attempted) == ("sent", True)
    assert _release(client, key="reply-2", digest=digest).status_code == 200
    assert _send(factory) is None and len(smtp.calls) == 1


def test_a_later_classified_reply_does_not_end_the_review_hold(sm, client, fake_llm, factory, smtp):
    ref = _held_by_failure(sm, client, fake_llm)
    mail = InboundEmail(from_email=LEAD, subject="Re: Hello", body_text="Out until Monday.",
                        message_id="<optout-2@lead.example>", in_reply_to=REAL_OUT, references=[REAL_OUT],
                        auto_submitted=True)
    with sm() as s:
        mailbox_id = s.query(Mailbox).filter(Mailbox.organization_id == ORG_A).one().id
        out = rh.process_mailbox_inbound(s, mail, mailbox_id=mailbox_id, organization_id=ORG_A)
        s.commit()
    assert out["action"] == "ignored_oos"
    _queue_reply(client, fake_llm, factory, ref)
    _assert_refused(_send(factory), sm, smtp, INBOUND_REVIEW_PENDING)


@pytest.mark.parametrize("action", ["pause", "mark-won"])
def test_pause_and_mark_won_cannot_silently_end_the_hold(sm, client, fake_llm, factory, smtp, action):
    ref = _held_by_failure(sm, client, fake_llm)
    cid = _contact_id(sm)
    assert client.post(f"/contacts/{cid}/{action}").status_code == 409
    assert _contact(sm)[0] == ContactStatus.NEEDS_REVIEW.value
    _queue_reply(client, fake_llm, factory, ref)
    _assert_refused(_send(factory), sm, smtp, INBOUND_REVIEW_PENDING)
    assert client.post(f"/contacts/{cid}/resume").status_code == 200
    assert client.post(f"/contacts/{cid}/{action}").status_code == 200      # ordinary behaviour afterwards


def test_resume_cannot_override_an_actual_optout(sm, client, fake_llm, factory, smtp):
    ref = _held_by_failure(sm, client, fake_llm)
    mail = InboundEmail(from_email=LEAD, subject="Re: Hello", body_text="unsubscribe",
                        message_id="<optout-3@lead.example>", in_reply_to=REAL_OUT, references=[REAL_OUT])
    with sm() as s:
        mailbox_id = s.query(Mailbox).filter(Mailbox.organization_id == ORG_A).one().id
        rh.process_mailbox_inbound(s, mail, mailbox_id=mailbox_id, organization_id=ORG_A)
        s.commit()
    assert client.post(f"/contacts/{_contact_id(sm)}/resume").status_code == 200
    assert _suppressions(sm) == [(LEAD, ORG_A, "unsubscribed")]
    _queue_reply(client, fake_llm, factory, ref)
    _assert_refused(_send(factory), sm, smtp, SUPPRESSED_REASON)


def test_a_review_hold_does_not_transfer_to_another_contact_or_tenant(sm, client, fake_llm, factory, smtp):
    _held_by_failure(sm, client, fake_llm)
    with sm() as s:
        seed_dispatch(s, org=ORG_A, idem="other-contact", email="other@example.com")
        seed_dispatch(s, org=ORG_B, idem="other-tenant", email=LEAD, mailbox=False,
                      sender_email="outreach@b.example.com")
        mailbox_b = s.query(Mailbox).filter(Mailbox.organization_id == ORG_B).one().id
        s.query(ExternalDispatch).filter_by(idempotency_key="other-tenant").one().mailbox_id = mailbox_b
        s.commit()
    results = [_send(factory), _send(factory)]
    assert [r.outcome for r in results] == ["sent", "sent"]
    assert sorted(c["to_email"] for c in smtp.calls) == sorted(["other@example.com", LEAD])
    assert _send(factory) is None and len(smtp.calls) == 2
    # and org A's key cannot even address org B's contact
    assert client.post(f"/contacts/{_contact_id(sm, org=ORG_B)}/resume").status_code == 404


def test_a_failure_committed_while_smtp_is_in_flight_cannot_recall_that_send(sm, client, fake_llm, factory, monkeypatch):
    """The remaining race, stated: the gate runs in Transaction B. An inbound that commits after B does not
    recall the message already being handed to SMTP; it does hold the next one."""
    ref = _world(sm)
    _thread_parent(sm)
    _queue_reply(client, fake_llm, factory, ref)
    _queue_reply(client, fake_llm, factory, ref, key="reply-2")

    def arrives_mid_smtp(_kw):
        if len(sender.calls) == 1:
            _llm_down(fake_llm)
            _deliver(sm, UNCLEAR)

    sender = FakeSender(on_call=arrives_mid_smtp)
    monkeypatch.setattr(w.settings, "live_sending_enabled", True)
    monkeypatch.setattr(w, "send_email", sender)
    assert _send(factory).outcome == "sent"
    second = _send(factory)
    assert (second.outcome, second.smtp_attempted, second.reason) == ("failed", False, INBOUND_REVIEW_PENDING)
    assert len(sender.calls) == 1


@pytest.mark.parametrize("body", [
    "a" + "\n" * 100_000 + "b", "a" + "\n \t" * 50_000 + "b", "a." + " " * 100_000 + "b",
    "Hi " * 30_000, "stop " * 30_000, "> q\n" * 30_000,
], ids=["blank-lines", "blank-lines-with-spaces", "spaces", "greetings", "stops", "quotes"])
def test_the_stop_request_rule_stays_fast_on_hostile_bodies(body):
    started = time.perf_counter()
    clf._check_unsubscribe_keywords(body)
    assert time.perf_counter() - started < 2.0


def _committed_elsewhere(kw, *, status, failed_reply=False):
    """Make the database differ from what the handler loaded, as another connection's commit would: the
    contact object in the handler's session stays stale. (SQLite cannot hold two writers, so this is done on
    the handler's own transaction; the PostgreSQL file covers real concurrent connections.)"""
    from sqlalchemy import update
    from sqlalchemy.orm import object_session

    contact = kw["contact"]
    session = object_session(contact)
    session.execute(update(Contact).where(Contact.id == contact.id).values(status=status.value)
                    .execution_options(synchronize_session=False))
    if failed_reply:
        session.add(Message(contact_id=contact.id, direction="inbound", body="(synthetic)", status="received",
                            message_id_header="<fast@lead.example>", classification_success=False,
                            classification_failure_reason="provider_unavailable"))
        session.flush()


@pytest.mark.parametrize("start,meanwhile", [
    (ContactStatus.NEEDS_REVIEW, ContactStatus.ACTIVE),     # an operator resumed
    (ContactStatus.ACTIVE, ContactStatus.PAUSED),           # an operator paused
    (ContactStatus.ACTIVE, ContactStatus.CLOSED_WON),       # an operator marked won
], ids=["resumed", "paused", "marked-won"])
def test_a_status_change_made_while_a_reply_is_being_classified_does_not_lose_its_hold(
    sm, client, fake_llm, factory, smtp, monkeypatch, start, meanwhile
):
    ref = _world(sm)
    _thread_parent(sm)
    _set_status(sm, start)
    if start == ContactStatus.NEEDS_REVIEW:
        _legacy_inbound(sm, success=False, mid="<first@lead.example>")
    _queue_reply(client, fake_llm, factory, ref)
    real = rh.classify_prospect_reply

    def status_changes_during_classification(**kw):
        _committed_elsewhere(kw, status=meanwhile)
        return real(**kw)

    monkeypatch.setattr(rh, "classify_prospect_reply", status_changes_during_classification)
    _llm_down(fake_llm)
    assert _deliver(sm, UNCLEAR)["action"] == "needs_review_classification_failed"
    expected = meanwhile if meanwhile == ContactStatus.CLOSED_WON else ContactStatus.NEEDS_REVIEW
    assert _contact(sm)[0] == expected.value
    _assert_refused(_send(factory), sm, smtp, INBOUND_REVIEW_PENDING)


def test_a_slower_classified_reply_does_not_overwrite_a_hold_committed_meanwhile(
    sm, client, fake_llm, factory, smtp, monkeypatch
):
    ref = _world(sm)
    _thread_parent(sm)
    _set_status(sm, ContactStatus.REPLIED)
    _queue_reply(client, fake_llm, factory, ref)
    real = rh.classify_prospect_reply

    def another_reply_fails_first(**kw):
        _committed_elsewhere(kw, status=ContactStatus.NEEDS_REVIEW, failed_reply=True)
        return real(**kw)

    monkeypatch.setattr(rh, "classify_prospect_reply", another_reply_fails_first)
    fake_llm.queue_response({"intents": ["positive_interest"], "confidence": 0.9, "reasoning": "x"})
    assert _deliver(sm, "Sounds interesting.")["classification_success"] is True
    assert _contact(sm)[0] == ContactStatus.NEEDS_REVIEW.value
    _assert_refused(_send(factory), sm, smtp, INBOUND_REVIEW_PENDING)


# ------------------------------------------------------------------ rows written by earlier releases
def _legacy_inbound(sm, *, success, mid):
    """An inbound row as an earlier release left it: the failure is on the message, the status was not moved."""
    with sm() as s:
        s.add(Message(contact_id=_contact_id(sm), direction="inbound", body="(synthetic)", status="received",
                      message_id_header=mid, classification_success=success,
                      classification_failure_reason=None if success else "provider_unavailable"))
        s.commit()


@pytest.mark.parametrize("status", [
    ContactStatus.NEW, ContactStatus.REPLIED, ContactStatus.ENGAGED, ContactStatus.EVALUATING,
    ContactStatus.MEETING_REQUESTED, ContactStatus.MEETING_SCHEDULED, ContactStatus.NEGOTIATING,
    ContactStatus.NEEDS_REVIEW,
], ids=lambda s: s.value)
def test_an_existing_unresolved_failure_is_held_and_resume_can_end_it(sm, client, fake_llm, factory, smtp, status):
    ref = _world(sm)
    _set_status(sm, status)
    _legacy_inbound(sm, success=False, mid="<old-1@lead.example>")
    _queue_reply(client, fake_llm, factory, ref)
    _assert_refused(_send(factory), sm, smtp, INBOUND_REVIEW_PENDING)

    assert client.post(f"/contacts/{_contact_id(sm)}/resume").json()["status"] == ContactStatus.ACTIVE.value
    _queue_reply(client, fake_llm, factory, ref, key="reply-2")
    assert _send(factory).outcome == "sent" and len(smtp.calls) == 1


@pytest.mark.parametrize("status,later_success", [
    (ContactStatus.ACTIVE, False),          # resume leaves exactly this behind: resolved
    (ContactStatus.ENGAGED, True),          # AMBIGUOUS: a newer classified reply followed
    (ContactStatus.PAUSED, False),          # AMBIGUOUS
    (ContactStatus.CLOSED_LOST, False),     # AMBIGUOUS
    (ContactStatus.CLOSED_WON, False),      # AMBIGUOUS
    (ContactStatus.SEQUENCE_COMPLETE, False),
], ids=["resumed", "newer-success", "paused", "closed-lost", "closed-won", "sequence-complete"])
def test_known_limit_an_old_failure_in_these_shapes_is_history_not_a_hold(
    sm, client, fake_llm, factory, smtp, status, later_success
):
    """Rows from earlier releases cannot show whether anyone reviewed these (docs, section 4). They are NOT
    turned into a permanent block; changing that needs a stored resolution marker (owner decision)."""
    ref = _world(sm)
    _set_status(sm, status)
    _legacy_inbound(sm, success=False, mid="<old-1@lead.example>")
    if later_success:
        _legacy_inbound(sm, success=True, mid="<old-2@lead.example>")
    _queue_reply(client, fake_llm, factory, ref)
    assert _send(factory).outcome == "sent" and len(smtp.calls) == 1


def test_latest_unclassified_null_is_distinct_from_failure_in_legacy_history(sm):
    _world(sm)
    _set_status(sm, ContactStatus.ENGAGED)
    cid = _contact_id(sm)
    _legacy_inbound(sm, success=False, mid="<old-failure@example.org>")
    _legacy_inbound(sm, success=None, mid="<latest-unknown@example.org>")
    with sm() as session:
        assert contact_send_block(session, cid) is None
    _set_status(sm, ContactStatus.NEEDS_REVIEW)
    with sm() as session:
        assert contact_send_block(session, cid) == INBOUND_REVIEW_PENDING


def test_native_contacts_keep_their_transitions_on_a_failed_classification(sm, fake_llm):
    from tests.test_leadboost_native_isolation import _native

    with sm() as s:
        _, k = _native(s, status=ContactStatus.ENGAGED.value, email="native@example.com")
        s.commit()
        _llm_down(fake_llm)
        mail = InboundEmail(from_email="native@example.com", subject="Re: x", body_text=UNCLEAR,
                            message_id="<native-1@example.com>", in_reply_to=None, references=[])
        rh.process_inbound_email_v2(s, mail, organization_id=None)
        s.commit()
        assert s.get(Contact, k.id).status == ContactStatus.ENGAGED.value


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
