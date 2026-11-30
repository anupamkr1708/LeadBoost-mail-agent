# Bounce handling: decision memo (issue #20, V6B)

**Status: a decision for the owner. Nothing is implemented** (`INCLUDE BOUNCES: YES` was not given). The issue asks to
"decide how bounces are seen and suppressed before real volume".

## 1. What exists today (read from the code; one experiment)

* **No bounce handling exists.** The word appears only as a label: `ContactStatus.SUPPRESSED` is commented
  "opted out / bounced" (`models.py` ~70), `suppression_list.reason` is commented "unsubscribed / bounced / manual"
  (`models.py` ~775), and the docs state `sent` means *SMTP accepted*, not delivered, so "bounces … are not
  observable here" (`operator_metrics.py` ~64, `OPERATOR_OBSERVABILITY.md` ~37, `architecture/SYSTEM_DESIGN.md` ~140).
  `FINAL_PRODUCTION_READINESS.md` and the README list it as deferred.
* **Nothing in the code ever writes `reason="bounced"`.** The only writers of the suppression list are the unsubscribe
  handler (`reason="unsubscribed"`) and `POST /suppress` (whatever the operator types).

Two kinds of bounce exist, and they behave differently:

| Kind | How it appears | What the Mailer does today |
|---|---|---|
| **Synchronous refusal** — the receiving server rejects the recipient during the SMTP conversation (e.g. 550 user unknown) | the SMTP call raises; the send is recorded as `FAILED` with the refusal text in `error_message` and **is not retried** (explicit refusals are not retried) | Visible to an operator by SQL ([`OPERATOR_ALERTS.md`](OPERATOR_ALERTS.md) §3), counted in `outcomes.failed_not_sent`. **Not suppressed**, so the same address can be tried again by a later request |
| **Asynchronous report** — the first server accepts, a later hop fails, and a delivery-status report (DSN) returns to the **sending mailbox** | arrives as ordinary inbound mail *if* that mailbox has IMAP polling configured | see the experiment below. If the mailbox has no IMAP configured the Mailer never sees it |

### Experiment: a delivery-failure report through the real inbound handler (SQLite, fake LLM; synthetic data)

A Postfix-style report (from `MAILER-DAEMON@mx.example`, body containing `550 5.1.1 … User unknown`) was fed to
`process_mailbox_inbound` for a LeadBoost-managed contact. Script and raw output are in the V6B test report
(`v6b_dsn_experiment*`); it is **not** a committed test, because pinning today's accidental behaviour would only make
the later implementation harder.

| Variant | Outcome |
|---|---|
| A. Replies to our Message-ID (threading headers present) **and** carries `Auto-Submitted` | matched to the contact; classified `out_of_office`; action `ignored_oos`; stored as an **inbound message of that contact**; **no suppression**; no LLM call |
| B. Threading headers present, **no** `Auto-Submitted` | matched to the contact; the bounce text **is sent to the LLM** for classification. In the experiment the fake LLM had no answer, so it ended in `needs_review`. What a real LLM would decide was **not observed** |
| C. **No** threading headers | not matched; retained in `unmatched_inbound_messages` (`reason=no_match`, from `MAILER-DAEMON@…`); contact untouched |

What is **not known** (not tested): whether the LeadBoost conversation panel shows a stored bounce as if the prospect
had replied; what real providers (Gmail, Microsoft 365, Yahoo) put in their reports (headers, `report-type`, whether
`In-Reply-To`/`References` are present). The prompt must not be read as claiming either.

## 2. Options

| | What | Cost | Risk |
|---|---|---|---|
| **1. Status quo + operator procedure** | Weekly: run the failed-dispatch SQL and the `unmatched_inbound_messages` query in [`OPERATOR_ALERTS.md`](OPERATOR_ALERTS.md) §3, look in the sending mailbox for "Undelivered" mail, and add confirmed dead addresses with `POST /suppress` (`reason: "bounced"`) | no code | Manual; fine at tens of messages, not at hundreds. A bounce that was threaded (variants A/B) is **not** visible in the unmatched table |
| **2. Detect reports in the existing IMAP poller** | Recognise a delivery-status report, find the original outbound `Message` by its Message-ID, record the failure and add a `bounced` suppression | small–medium; **no migration needed** (uses `suppression_list`, `Message.detected_intent`) | Forged "bounces" (someone mailing the mailbox a fake report) — mitigated by requiring the referenced Message-ID to be one we sent |
| **3. Provider webhooks** | Receive bounce events from an ESP/SMTP API | new integration, new secret, tenant mapping | Locks to a provider; the Mailer sends through each mailbox's own SMTP, so there is no single provider to hook |

## 3. Recommendation

1. **Now (before the first real send): option 1.** It needs no code and is enough for the controlled hosted run and the
   first low-volume weeks. Put the weekly check in the owner's routine; the SQL is already validated on PostgreSQL 16.
2. **Before volume grows past what one person can eyeball (a starting trigger: about 50 sends a day, or any
   week with more than a couple of failures/bounces): option 2.** A bounce rate above roughly 2% is commonly treated as a
   deliverability warning sign by mailbox providers — general industry guidance, **not** measured here.
3. Option 3 only if the product moves to a single ESP.

## 4. Minimal design for option 2 (if you later switch `INCLUDE BOUNCES: YES`)

* **Where:** `mail/reply_handler_v2.py`, at the start of `process_mailbox_inbound`, **before** correlation and
  classification, so a report never reaches the LLM and never becomes a "reply".
* **Detect (deterministic, no LLM):** `Content-Type: multipart/report; report-type=delivery-status` (needs the IMAP reader
  to expose the content type — a small addition to `InboundEmail`, default off), or, as a fallback, a `From` local part of
  `mailer-daemon` / `postmaster` with a delivery-failure subject.
* **Match:** by `In-Reply-To`/`References`, else by the original Message-ID inside the report; only a Message-ID of an
  **outbound `Message` of the same organisation** counts. The suppressed address is that message's **contact**, never an
  address parsed from the report body.
* **Hard vs soft:** a final `Status: 5.x.x` is a hard bounce → add `SuppressionEntry(reason="bounced")` (org-scoped like
  unsubscribe) and mark the report; `4.x.x` (mailbox full, deferred) → record only, never suppress. Out-of-office and
  auto-replies stay as they are.
* **Store:** the report as an inbound `Message` with `detected_intent="bounce"` (an existing column), so no migration.
  The dispatch row stays `sent` ("accepted" is still what it means).
* **Visibility in LeadBoost:** the five-state public vocabulary is frozen, so a bounce would **not** appear in LeadBoost
  without a contract change (backlog item in #21). It would be visible to the operator only.
* **Tests:** a corpus of reports (Postfix, Gmail, Microsoft 365, Yahoo — collected from the owner's own mailbox when real
  ones arrive; fixtures must be synthetic or scrubbed); hard bounce suppresses once and idempotently; soft does not; an OOO
  is untouched; a forged report naming a Message-ID we never sent does nothing; a bounce for contact A cannot suppress B;
  the LLM is never called; the full Mailer regression gate.

## 5. Decision needed

Confirm option 1 as the pre-launch procedure, and set the trigger at which option 2 becomes a work item.
