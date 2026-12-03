# Data retention — Mailer (issue #20, V6B)

A short inventory, not a policy. **Current retention is: keep everything, forever.** The decisions at the end are the
owner's; none is implemented. Sources: `mailer_agent/models.py`, the route modules under `mailer_agent/api/`, and a search
for deletion code (below). The LeadBoost half is `backend/docs/DATA_RETENTION.md` in LeadBoost-saas.

## 1. What personal data is stored, and where

| Table | Personal or sensitive columns | Who it is about |
|---|---|---|
| `contacts` | `email`, `name`, `context_notes`, `memory_summary` | prospects |
| `messages` | `subject`, `body` (every outbound and inbound message), `references_header`, `semantic_analysis` (JSON: the classifier's reading of a reply), `detected_intent`, `error_message` | prospects and the sender |
| `external_dispatches` | `grounding_context` (JSON: facts about the lead that the draft was grounded on), `idempotency_key`, `error_message`, and the approval evidence `approved_content_sha256` / `approved_at` (a hash, not text) | prospects |
| `suppression_list` | `email`, `reason` | people who opted out or were blocked |
| `unmatched_inbound_messages` | `from_email`, `subject`, `body`, `references_header` — mail that matched no contact, **including third-party mail** | anyone who wrote to a connected mailbox |
| `mailboxes` | `email_address`, `smtp_host`, `smtp_username`, `imap_host`, `imap_username`; the passwords are stored **encrypted** (`smtp_password_enc`, `imap_password_enc`, Fernet; see `SECURITY_AND_SECRETS.md`) | the sending identity |
| `campaigns` | `sender_name`, `sender_email`, `reply_to_email` | the sender |
| `worker_runtime_status`, `worker_cycle_status` | process identifiers and counts only | none |

The messages themselves are also in the connected mailboxes at the mail provider, which this system does not control.

## 2. What deletes or exports data today

* **Deletion: none for personal data.** There is no delete route in any API module, and no code removes contacts,
  messages, dispatches, suppression rows or unmatched inbound mail (a comment in `models.py` ~617 says the dispatch table
  is never deleted from). The only deletes in the code base are the heartbeat rows of dead worker processes, removed
  after a **72-hour** window (`worker_status.py`, "retention").
* **Pause, not delete:** `POST /contacts/{id}/pause` stops further follow-ups for a contact; `PATCH /mailboxes/{ref}`
  can change a mailbox's settings. Neither erases anything.
* **Export: no dedicated export.** A contact's messages can be read with `GET /contacts/{id}/thread`, and the dispatch
  and conversation endpoints return per-action data. Unmatched inbound mail has **no API or UI**; it is read with SQL
  (`OPERATOR_OBSERVABILITY.md`) and "is never pruned automatically".
* **Opting out** is not erasure: it *adds* a row (`suppression_list`) and must be kept for the opt-out to keep working.
  A suppression of one organisation blocks every organisation (see [OPTOUT_SUPPRESSION_TRACE.md](OPTOUT_SUPPRESSION_TRACE.md), G9).

So a person's request to "delete my data" can today only be met by an operator with database access, by SQL, with the
risks that carries. The schema is deliberate about this: `messages.contact_id` and `contacts.campaign_id` **cascade**, but
every foreign key from `external_dispatches` (to campaign, contact, message, mailbox) is **`RESTRICT`**, because a dispatch
row is the durable idempotency/reconciliation record. The database therefore **refuses** to delete a contact that has a
dispatch; an erasure procedure must first decide what to do with those rows (delete them, which loses the retry
protection for that key, or blank the personal fields and keep the row).

## 3. Proposals — decisions for the owner (no code is written)

| # | Proposal | Trade-off |
|---|---|---|
| R1 | **Deletion on request:** a documented operator procedure first (one transaction per e-mail address: unmatched mail, messages, contact; for dispatch rows either delete after the work is finished or blank `grounding_context`/`error_message`; **keep the suppression row**), then an endpoint if requests become frequent | Must not run while a dispatch for that person is in flight; must be rehearsed on a restored copy first, like the other operations |
| R2 | **TTL for unmatched inbound mail** (it holds third-party addresses and bodies); for example 90 days after `resolved_at` or `created_at` | Loses forensic history; the table already has `resolved_at` |
| R3 | **TTL for message bodies and drafts** of closed conversations, keeping metadata (timestamps, intent, digests) | Weakens the audit trail of exactly what was approved and sent; the digest of the approved text survives but the text would not |
| R4 | **Held drafts expire** (documented limitation today: they wait forever) | Needs a sweep and a new terminal state, i.e. a production change |
| R5 | **Retain the evidence you need**: decide how long approved-content evidence must be kept (it is what proves what was sent) | Legal/contractual input I cannot supply |

What I cannot know: which jurisdictions' rules apply to your prospects, any contractual retention duties, and the backup
retention at the database provider (`FACTS: SUPABASE` was not supplied). Backups outlive a deletion until they roll off.
