# Known limitations (Mailer)

Traced to code at Mailer `ba1ad9de1fd03241ee8b16b9ca6661d91efb04f9` (read 2026-12-03). Line numbers are approximate.
Test runs are evidence only for the revision, services and inputs they exercised; synthetic runs used disposable
SMTP and Dovecot, not a real mailbox provider. No hosted acceptance result exists
([LeadBoost-saas #20](https://github.com/anupamkr1708/LeadBoost-saas/issues/20)). The product-level page lives in
LeadBoost-saas `backend/docs/KNOWN_LIMITATIONS.md`.

## Words used consistently

| Word | Means here | Does **not** mean |
|---|---|---|
| accepted | The API stored the dispatch and answered. Nothing has been sent. | Sent or approved. |
| sent | The SMTP server accepted the message (`SendOutcome.SENT`). | Delivered, read, or not bounced. |
| received | The IMAP poll fetched an inbound message and proved which mailbox owns it; it is stored as a `Message`. | Every reply was seen: unmatched or ambiguous mail goes to `unmatched_inbound_messages` and is not a reply. |
| unknown | An error during or after `sendmail()`, lease expiry or drain deadline: the message may or may not have left. Never re-queued or blindly resent. | Failed. |
| held | A managed-reply draft in `awaiting_approval`: persisted, not sendable. | Queued. |

## Claims traced to code

| Topic | What the code does | Evidence |
|---|---|---|
| One-sender rule | The sender is the organization's one ACTIVE mailbox; none or several → 409 and nothing queued. There is no mailbox id in the request. | `api/integrations.py` (~L137–164), `api/integrations_generated.py` (~L29, ~L274), `docs/API_AND_INTEGRATION.md` (~L45) |
| How SMTP is provisioned | Customer-side: LeadBoost creates or updates the mailbox through `POST/PATCH /mailboxes` with a tenant key; credentials are Fernet-encrypted with `MAILBOX_ENCRYPTION_KEY`. Operator-side: the tenant key map `ORG_KEY_MAP`, the operator key and the encryption key are environment settings. | `api/mailboxes.py`, `mailbox_secrets.py`, `config.py`, `docs/C13_DEPLOYMENT_RUNBOOK.md` (~L123–157) |
| How inbound IMAP is provisioned | `PATCH /mailboxes/{ref}` with `imap_host`, `imap_port`, `imap_username`, `imap_password` all together or none. LeadBoost does not send them ("LeadBoost does not yet provision IMAP settings"), so an operator does it with the tenant key. | `api/mailboxes.py` (~L151), `docs/C13_DEPLOYMENT_RUNBOOK.md` (~L231) |
| SMTP outcomes | `SENT`, `FAILED` (definitely not sent; may retry) and `UNKNOWN` (never auto-retransmitted; an operator reconciles). SMTP is not exactly-once. | `mail/sender.py` (~L20–35, `AmbiguousSendError`) |
| Public delivery vocabulary | `queued | sending | sent | failed | unknown`. `generating` and `awaiting_approval` are shown as `queued`; `cancelled` as `failed`. The true state is only on the reply-draft endpoint. | `models.py` `LEGACY_PUBLIC_STATE` (~L461) |
| Held draft lifetime | No lease, no expiry. Leaves `awaiting_approval` only by release (hash-checked, → queued) or cancel (→ cancelled, terminal); a released draft cannot be cancelled. | `models.py` (~L433–446), `api/integrations_reply_drafts.py` |
| Suppression and review holds | Exact-match, not case-folded, on `suppression_list.email`. Worker, native outreach and follow-up check any organization; native auto-reply checks the campaign organization only. The worker also refuses a contact marked `suppressed`, and one with an unreviewed **failed** inbound classification. **Open:** with no LLM configured a reply is not recorded as failed, so only the deterministic opt-out phrases apply (`test_known_gap*`); some rows from earlier releases cannot show whether a failure was reviewed; a send already past the gate is not recalled; LeadBoost sees only `failed` and has no resume action. | `suppression.py`, `send_eligibility.py`, `docs/OPTOUT_SUPPRESSION_TRACE.md`, `tests/test_optout_suppression_trace.py` |
| Bounces | None. Nothing writes `reason="bounced"`. | `docs/BOUNCE_HANDLING_MEMO.md` |
| Retention | Keep everything; no deletion code. | `docs/DATA_RETENTION.md` |
| CI | pytest jobs fail the build; Ruff (`--exit-zero`), `pip-audit … \|\| true` and `bandit … \|\| true` only report. | `.github/workflows/ci.yml` (~L48–72) |
| Single worker | The worker must not be started in more than one instance, so sending does not scale out. | `docs/DEPLOYMENT.md` (~L26) |
