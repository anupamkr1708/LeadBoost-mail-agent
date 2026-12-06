# Changelog

Notable changes to the LeadBoost Mailer, newest first. Dates are merge dates on `main`. This repository has no release
tags yet; the exact commands are in [`docs/RELEASE_HYGIENE.md`](docs/RELEASE_HYGIENE.md#tags). Hosted acceptance is tracked in
the SaaS repository, issue [#20](https://github.com/anupamkr1708/LeadBoost-saas/issues/20); nothing below claims it.

## Unreleased

- LeadBoost-managed sends are refused at the worker (no SMTP) for a contact marked `suppressed` with no list entry,
  and while a failed classification of its inbound reply is unreviewed. `Please stop contacting me.` is now a
  deterministic unsubscribe. Failed classification moves LeadBoost contacts to `needs_review` from every
  non-suppressed state; `pause` and `mark-won` answer 409 until `resume`. No schema change. Open cases, including a
  Mailer with no LLM configured: [`docs/OPTOUT_SUPPRESSION_TRACE.md`](docs/OPTOUT_SUPPRESSION_TRACE.md) section 4.

## Unreleased (V6C)

- Release hygiene: weekly grouped Dependabot configuration (pip, GitHub Actions), this changelog, tag procedure.
  No dependency version changed.
- Honest product claims: `docs/KNOWN_LIMITATIONS.md` (accepted / sent / received / unknown, one-sender rule, SMTP and
  IMAP provisioning, suppression gaps) and README wording ("delivers" became "sends"; bounce limitation stated plainly).
- Local, read-only operational measurements: `scripts/c95_ops_measure.py`, `docs/OPS_MEASUREMENTS.md`, SQLite and
  opt-in PostgreSQL fixture tests. No schema, migration or instrumentation change.

## 2026-12-03 — [#32](https://github.com/anupamkr1708/LeadBoost-mail-agent/pull/32) C9.5 operability (V6B)

Alert checker with a transport test, opt-out suppression trace (including two documented `test_known_gap` cases),
rollout and test-baseline documents. Merge commit `ba1ad9de1fd03241ee8b16b9ca6661d91efb04f9`; runtime code is
unchanged from the C9.5 target below (identical `mailer_agent/` and `migrations/` trees).

## 2026-11-29 — [#31](https://github.com/anupamkr1708/LeadBoost-mail-agent/pull/31) C9.5 rollout rehearsal (V6A)

Synthetic rollout rehearsal harness and documents. Merge commit `c388576`.

## 2026-11-23 — [#30](https://github.com/anupamkr1708/LeadBoost-mail-agent/pull/30) C9.5 Mailer hardening

Merge commit `ec8dd1a81017f341181dbb564ffa9e6b31f69902` — the **C9.5 feature/tag target** for this repository, and the
commit the SaaS cross-service CI is pinned to.

## 2026-11-19 — [#28](https://github.com/anupamkr1708/LeadBoost-mail-agent/pull/28) Managed reply content approval

Exact-content approval for managed replies (digest-verified approved content), legacy queued-reply rollout block.
Merge commit `58439e7`.
