# Opt-out and suppression: end-to-end trace (issue #20, V6B)

Question asked: when a person asks to stop, is there **any** path on which the Mailer still sends to them?
Method: read the code, then drive each path through the real functions in tests. **No production code was changed.**
Line numbers are approximate and refer to `main` at the time of writing. "Pinned" means a test fixes today's
behaviour; "KNOWN GAP" tests assert the *current* (unsafe-looking) behaviour on purpose, with a `FLIP` comment marking
the lines to invert when a fix is made.

New tests: [`tests/test_optout_suppression_trace.py`](../tests/test_optout_suppression_trace.py) (16 tests, each with
a mutation check recorded in the V6B test report).

## 1. From "unsubscribe" to the suppression list

| Step | Where | What happens |
|---|---|---|
| 1. Inbound arrives | `mail/reply_handler_v2.py` `process_mailbox_inbound` (IMAP poll) or `process_inbound_email_v2` (webhook) | Correlated to a contact by threading headers, else by e-mail fallback inside the organisation |
| 2. Deterministic floor | `semantic/classifier.py` ~274 and `_check_unsubscribe_keywords` ~351 | Case-insensitive substring match over the **whole body** for exactly: `unsubscribe`, `remove me`, `stop emailing`, `opt out`, `opt-out`, `take me off`, `do not contact`. **No LLM call.** Runs **before** the auto-submitted check (~278) and before any LLM use (~283) |
| 3. Otherwise | classifier | LLM classification; if unavailable or failing, the result is a failure / "needs human review" |
| 4. Act | `reply_handler_v2.py` ~429 | `UNSUBSCRIBE` is handled **first**, before the integration-managed branch (~441), so it applies to LeadBoost contacts too |
| 5. Record | `_handle_unsubscribe` ~930 | Adds `SuppressionEntry(email=contact.email, organization_id=<campaign org>, reason="unsubscribed")` if not already present; tries the `UNSUBSCRIBED` state transition; clears `next_action_at` |

## 2. Every place a send can happen, and its gate

| Path | Gate (file ~line) | Scope of the match | Covered by |
|---|---|---|---|
| LeadBoost-driven outreach and managed replies (the worker) | `mail/external_dispatch_worker.py` ~494: `is_email_suppressed(db, contact.email)`; after the approved-digest and mailbox checks, **before** grounding and the live-send flag; failure = `FAILED`, reason `suppressed: …`, SMTP not attempted | any organisation (the org is ignored), exact string | existing `test_external_dispatch_worker.py::test_suppressed_recipient_blocks_smtp_and_fails` and `::test_suppression_from_another_org_also_blocks_like_the_legacy_default`; **new**: opt-out reply → held draft → approve → blocked; prior suppression → blocked at send |
| Native initial outreach | `followup/engine_v2.py` ~96 | any org, exact | **new** `test_native_initial_outreach_never_sends_to_a_suppressed_address` |
| Native follow-up | `followup/engine_v2.py` ~237 | any org, exact | **new** `test_native_followup_never_sends_to_a_suppressed_address` |
| Adding contacts to a native campaign | `api/campaigns.py` ~114 and ~200 | any org, exact | existing `tests/e2e/test_full_lifecycle.py::…::test_suppressed_contact_is_skipped_at_add_time`, `tests/test_flow.py::test_suppression_blocks_future_adds` |
| Native auto-reply | `reply_handler_v2.py` ~1117: `is_suppressed(…, org_id=campaign org)` | **this organisation only** | existing `tests/e2e/test_full_lifecycle.py::…::test_suppressed_contact_reply_is_not_auto_sent` |
| Native manual approval of a draft | `api/messages.py` ~190 | any org, exact | existing `test_approval_safety_gate.py::test_suppressed_contact_blocks_send_even_if_grounded` |
| LeadBoost UI / LeadBoost backend | none: LeadBoost contains no suppression or unsubscribe code (grep over `backend/`, excluding tests and migrations, is empty) | — | the Mailer's `failed` is all LeadBoost can learn |

**Conclusion for the paths above:** once an address is in the list *by the exact string the contact stores*, no path
sends to it (the one scoping difference: native auto-reply checks the organisation only; every other path checks all).

## 3. Gaps (reported, not fixed)

The fixes for G1 and G2 are production changes and need your decision; `INCLUDE OPTOUT FIX` was not switched on.

| # | Gap | Evidence | Consequence | My assessment |
|---|---|---|---|---|
| **G1** | An opt-out phrase outside the 7-phrase floor ("Please stop contacting me", "don't contact me", "no more emails") is **not** suppressed when classification fails (LLM down, not configured, rate-limited). The reply is routed to human review (`needs_review`) | `test_known_gap_a_clear_optout_outside_the_keyword_floor_is_not_suppressed_when_the_llm_is_down` | Nothing is suppressed. The Mailer then accepts, drafts, releases and **sends** a managed reply to that person; the C9.5 human approval is the only remaining barrier | **Highest.** Only reachable when the LLM is unavailable (with a working LLM, an opt-out is expected to classify as `UNSUBSCRIBE`; that was *not* tested with a real LLM) |
| **G2** | The managed send gate reads the suppression **list** only; the contact's own status (`needs_review`, `suppressed`) is not consulted | `test_known_gap_nothing_on_the_mailer_stops_a_managed_send_to_a_needs_review_contact`. Also observed: after an opt-out on a LeadBoost-managed contact the status stays `new` (no `NEW → suppressed` transition exists); the list entry is the only record | Any state that should mean "do not contact" but has no list entry does not stop a send | High (same root as G1) |
| G3 | Suppression is enforced only at send time. A suppressed address is still accepted, a draft is still generated (an LLM call is spent) and the owner is told "queued" after approving; the worker then fails it | `test_prior_suppression_is_enforced_at_send_not_at_acceptance` | Wasted LLM spend and a confusing UI state; **no mail** | Low |
| G4 | A held draft is not cancelled when its contact opts out; it waits (held drafts never expire) | first new test | Safe: approving it fails at the worker | Low |
| G5 | Matching is exact and case-sensitive. `POST /suppress` stores the address as typed; contacts keep the case they were given | `test_known_limit_suppression_match_is_exact_not_case_folded` | `Lead@Example.com` suppressed ≠ `lead@example.com` | Medium-low; trivial to fix, but a behaviour change |
| G6 | An autoresponder whose text contains "unsubscribe" (newsletter footers do) is treated as an opt-out | `test_the_keyword_floor_outranks_the_auto_submitted_signal` | Over-suppression: the safe direction | Accepted |
| G7 | The Mailer adds no `List-Unsubscribe` header and no unsubscribe footer. Headers set: `Subject`, `From`, `To`, `Message-ID`, optional `Reply-To`, `In-Reply-To`, `References` (`mail/sender.py` ~180–191). Whether a generated body contains an opt-out line depends on the LLM prompt (not checked) | code | A person has no mechanism except replying; mailbox providers expect one for volume senders | Matters for deliverability more than for safety; see [SENDING_DOMAIN_CHECKLIST.md](SENDING_DOMAIN_CHECKLIST.md) |
| G8 | Native initial outreach to a suppressed `new` contact returns `skipped_suppressed` but leaves it `new` with a due `next_action_at`; the scheduler re-claims and re-skips it each cycle | `test_native_initial_outreach_…` | Churn, no send | Low |
| G9 | An opt-out recorded for one organisation blocks every organisation (the worker ignores the org) | `test_known_limit_suppression_in_one_org_blocks_every_org`; documented trade-off in `SECURITY_AND_SECRETS.md` (line ~24) | By design; a deletion request must consider it | Accepted |
| G10 | A delivery-failure report (bounce) is never turned into a suppression | [BOUNCE_HANDLING_MEMO.md](BOUNCE_HANDLING_MEMO.md) | Repeated sends to dead addresses | Decision memo |

## 4. Smallest fix options, if you switch `INCLUDE OPTOUT FIX: YES` later (each its own commit, with tests)

1. **G1/G2 together:** in the worker's gate (and the native engines), also refuse when the contact's status is `suppressed`,
   and when the contact is `needs_review` *because an inbound reply failed classification* — the second condition needs a
   marker that does not exist today, so it may require a schema field (stop and ask before any migration).
2. **Widen the floor** with more phrases (cheap, still incomplete; keep the LLM as the semantic layer).
3. **G5:** lower-case on write and on compare. Existing mixed-case rows would need a one-off data fix.

## 5. What this does not prove

Not run: a real LLM classifying real opt-out phrasing; the hosted system; PostgreSQL-specific behaviour (the new tests are
SQLite); LeadBoost's display of a `failed` dispatch.
