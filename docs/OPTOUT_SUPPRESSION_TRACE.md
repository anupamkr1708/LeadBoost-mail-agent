# Opt-out and suppression: end-to-end trace (issue #20, V6B)

Question asked: when a person asks to stop, is there **any** path on which the Mailer still sends to them?
Method: read the code, then drive each path through the real functions in tests. The trace was first written
without production changes (V6B). G1 and G2 have since been fixed for integration-managed sends; what is and is
not covered is in sections 3 and 4. Line numbers are approximate. "Pinned" means a test fixes the behaviour;
a "KNOWN GAP" test asserts unsafe-looking behaviour on purpose, with a `FLIP` comment on the lines to invert.

Tests: [`tests/test_optout_suppression_trace.py`](../tests/test_optout_suppression_trace.py) (SQLite) and the
contact-state cases at the end of [`tests/test_external_dispatch_postgres.py`](../tests/test_external_dispatch_postgres.py).

## 1. From "unsubscribe" to the suppression list

| Step | Where | What happens |
|---|---|---|
| 1. Inbound arrives | `mail/reply_handler_v2.py` `process_mailbox_inbound` (IMAP poll) or `process_inbound_email_v2` (webhook) | Correlated to a contact by threading headers, else by e-mail fallback inside the organisation |
| 2. Deterministic floor | `semantic/classifier.py` `_check_unsubscribe_keywords` | Case-insensitive substring match over the **whole body** for `unsubscribe`, `remove me`, `stop emailing`, `opt out`, `opt-out`, `take me off`, `do not contact`; plus one narrow sentence rule, `(please) stop contacting me/us`, that must be a sentence of its own (not negated, not a question, not qualified, not a `>` quoted line). **No LLM call.** Runs **before** the auto-submitted check (~278) and before any LLM use (~283) |
| 3. Otherwise | classifier | LLM classification. A failing provider gives `success=False`. **No LLM configured** gives `success=True`, neutral, "needs human review" (not a failure; see G1b) |
| 3a. Failure on a LeadBoost contact | `reply_handler_v2.py`, `state_machine.py` `INBOUND_UNCLASSIFIED` | The failure is written on the inbound message and the contact moves to `needs_review` from any state except `suppressed`. Native contacts keep the previous `NEEDS_HUMAN` edges |
| 4. Act | `reply_handler_v2.py` ~429 | `UNSUBSCRIBE` is handled **first**, before the integration-managed branch (~441), so it applies to LeadBoost contacts too |
| 5. Record | `_handle_unsubscribe` ~930 | Adds `SuppressionEntry(email=contact.email, organization_id=<campaign org>, reason="unsubscribed")` if not already present; tries the `UNSUBSCRIBED` state transition; clears `next_action_at` |

## 2. Every place a send can happen, and its gate

| Path | Gate (file ~line) | Scope of the match | Covered by |
|---|---|---|---|
| LeadBoost-driven outreach and managed replies (the worker) | `mail/external_dispatch_worker.py` Transaction B: `is_email_suppressed(db, contact.email)`, then `send_eligibility.contact_send_block(db, contact.id)`; after the approved-digest and mailbox checks, **before** grounding and the live-send flag; refusal = `FAILED` with a fixed reason, SMTP not attempted | list: any organisation, exact string. Contact state: this contact row only | existing `test_external_dispatch_worker.py::test_suppressed_recipient_blocks_smtp_and_fails` and `::test_suppression_from_another_org_also_blocks_like_the_legacy_default`; **new**: opt-out reply → held draft → approve → blocked; prior suppression → blocked at send |
| Native initial outreach | `followup/engine_v2.py` ~96 | any org, exact | **new** `test_native_initial_outreach_never_sends_to_a_suppressed_address` |
| Native follow-up | `followup/engine_v2.py` ~237 | any org, exact | **new** `test_native_followup_never_sends_to_a_suppressed_address` |
| Adding contacts to a native campaign | `api/campaigns.py` ~114 and ~200 | any org, exact | existing `tests/e2e/test_full_lifecycle.py::…::test_suppressed_contact_is_skipped_at_add_time`, `tests/test_flow.py::test_suppression_blocks_future_adds` |
| Native auto-reply | `reply_handler_v2.py` ~1117: `is_suppressed(…, org_id=campaign org)` | **this organisation only** | existing `tests/e2e/test_full_lifecycle.py::…::test_suppressed_contact_reply_is_not_auto_sent` |
| Native manual approval of a draft | `api/messages.py` ~190 | any org, exact | existing `test_approval_safety_gate.py::test_suppressed_contact_blocks_send_even_if_grounded` |
| LeadBoost UI / LeadBoost backend | none: LeadBoost contains no suppression or unsubscribe code (grep over `backend/`, excluding tests and migrations, is empty) | — | the Mailer's `failed` is all LeadBoost can learn |

**Conclusion for the paths above:** once an address is in the list *by the exact string the contact stores*, no path
sends to it (the one scoping difference: native auto-reply checks the organisation only; every other path checks all).

## 3. Fixed for integration-managed sends (formerly G1, G2)

The worker refuses a queued dispatch, with zero SMTP calls, when any of these holds:

| Reason stored in `external_dispatches.error_message` | Condition | Permanent? |
|---|---|---|
| `suppressed: recipient is on the suppression list; not sent` | list entry (unchanged). Now also created by `Please stop contacting me.` with no working LLM | yes |
| `suppressed: contact is marked suppressed; not sent` | `contacts.status = suppressed`, with or without a list entry | yes (no transition out) |
| `inbound_review_pending: a reply that could not be classified awaits review; not sent` | status `needs_review` and a failed inbound classification; or status `new`, `replied`, `engaged`, `evaluating`, `meeting_requested`, `meeting_scheduled` or `negotiating` and the **newest** inbound classification failed | no: until an operator resumes |

**What happens to the draft.** A held (`awaiting_approval`) draft is not touched when the reply arrives. If it is
then approved, the release succeeds and the worker moves the dispatch `queued -> failed`. `failed` is terminal:
nothing retries it, and resume does not revive it. LeadBoost has already recorded the action as `submitted`
(accepted by the Mailer); its conversation view shows Mailer delivery state `failed`. The reason text is not
exposed to LeadBoost. An operator reads it from `external_dispatches.error_message` or the worker log
(`external_dispatch refused by contact state contact_id=…`).

**Operator path.** Read the reply (`GET /contacts/{id}/thread`), then `POST /contacts/{id}/resume` with the
tenant's API key. If it was an opt-out, add it with `POST /suppress` **before** resuming, using the address exactly
as the contact stores it. Resume never removes a list entry and cannot leave `suppressed`. `pause` and `mark-won`
answer 409 while the review is pending, because either would leave `needs_review` without a review. A later reply,
classified or not, does not end a `needs_review` hold. A new message to the contact then needs a new LeadBoost
action. LeadBoost has no resume button, and it keeps one reply action per inbound message, so the refused reply
cannot be re-requested for the same inbound.

**Timing.** The gate reads committed rows in Transaction B and takes no lock. A reply that is still in the mailbox,
still being classified (its transaction is open), or that commits after Transaction B does not stop the send
already in hand, and nothing is recalled. A poll that crashes commits no review. Inbound handling and
`pause`/`resume`/`mark-won` do lock the contact row while they change its status, so none of them overwrites a
hold the other is writing. One limit remains: a `resume` that runs after a new failure has committed counts as
reviewing that one too, so read the thread immediately before resuming.

## 4. Still open

| # | Gap | Evidence | Consequence | Assessment |
|---|---|---|---|---|
| **G1b** | **No LLM configured** (as opposed to a failing one): the reply is recorded as classified (`success=True`, neutral). Only the deterministic phrases protect the recipient | `test_known_gap_a_reply_received_with_no_llm_configured_is_not_held` | An approved managed message can still be sent after an opt-out worded outside the floor | **Owner decision.** Holding these would also hold LeadBoost's continuous lifecycle test, which approves replies to inbound mail polled with no LLM, and LeadBoost cannot resume |
| **R1** | Rows from **earlier releases**: a failed classification on a contact now `paused`, `closed_lost`, `closed_won` or `sequence_complete`, or one followed by a newer classified reply, cannot be told apart from one an operator already resolved. `active` is treated as resolved (it is what resume leaves behind) | `test_known_limit_an_old_failure_in_these_shapes_is_history_not_a_hold` | Not held | **Owner decision.** Needs a stored resolution marker to decide mechanically; see the review query below |
| **R2** | Native campaigns: `POST /messages/{id}/approve` reads the list only, not the contact's status | code (`api/messages.py`) | A human approving a native draft can send to a contact in `needs_review` | Unchanged: that call is itself the human review |
| **R3** | Inbound mail that matches no contact, or more than one, is retained as unmatched and holds nothing | `_correlate_mailbox_inbound` | An opt-out there is not applied | Unchanged |
| G3 | Suppression and review holds are enforced only at send time. The request is still accepted, a draft generated and approval accepted | `test_prior_suppression_is_enforced_at_send_not_at_acceptance` | Wasted LLM spend, confusing UI; **no mail** | Low |
| G4 | A held draft is not cancelled when its contact opts out; it waits (held drafts never expire) | first test | Safe: approving it fails at the worker | Low |
| G5 | List matching is exact and case-sensitive | `test_known_limit_suppression_match_is_exact_not_case_folded` | `Lead@Example.com` suppressed ≠ `lead@example.com` | Medium-low; a behaviour change |
| G6 | An autoresponder whose text contains "unsubscribe" is treated as an opt-out | `test_the_keyword_floor_outranks_the_auto_submitted_signal` | Over-suppression: the safe direction | Accepted |
| G7 | No `List-Unsubscribe` header and no unsubscribe footer | `mail/sender.py` | A person has no mechanism except replying | Deliverability; see [SENDING_DOMAIN_CHECKLIST.md](SENDING_DOMAIN_CHECKLIST.md) |
| G8 | Native initial outreach to a suppressed `new` contact leaves it `new` with a due `next_action_at` | `test_native_initial_outreach_…` | Churn, no send | Low |
| G9 | An opt-out recorded for one organisation blocks every organisation at the worker | `test_known_limit_suppression_in_one_org_blocks_every_org` | By design | Accepted |
| G10 | A bounce is never turned into a suppression | [BOUNCE_HANDLING_MEMO.md](BOUNCE_HANDLING_MEMO.md) | Repeated sends to dead addresses | Decision memo |

**Review query for R1** (read-only; ids and states only):

```sql
SELECT c.id AS contact_id, ca.organization_id, c.status, max(m.id) AS newest_failed_inbound_id
FROM contacts c
JOIN campaigns ca ON ca.id = c.campaign_id AND ca.integration_source IS NOT NULL
JOIN messages m ON m.contact_id = c.id AND m.direction = 'inbound' AND m.classification_success IS FALSE
WHERE c.status NOT IN ('needs_review', 'suppressed', 'active')
GROUP BY c.id, ca.organization_id, c.status
ORDER BY c.id;
```

It also lists contacts the gate already holds. For one that should be held and is not, `POST /suppress` is the
available action.

**If R1 must be decided mechanically**, the smallest additive design is one nullable column,
`messages.review_resolved_at`, written by resume for that contact's failed inbound rows; no new index (reads are
already by `contact_id`, and the tenant is reached through the contact's campaign). Old rows would be NULL, so a
backfill decision is still required for them, and code that predates the column ignores it. Nothing in this change
adds or needs it.

## 5. Rollout note

No schema or migration change. Restart the API and the scheduler together: an old scheduler neither moves
`engaged`-type contacts to `needs_review` nor applies the new gate, and an old API still lets `pause`/`mark-won`
lift a hold. On first run, contacts already in `needs_review` after a failed classification become held, so queued
dispatches to them will fail rather than send. Rolling back removes the gate; contacts moved to `needs_review`
stay there.

## 6. What this does not prove

Not run: a real LLM classifying real opt-out phrasing; the hosted system; a real mail provider. Phrases other than
those listed depend on the LLM, or on the review hold when it fails.
