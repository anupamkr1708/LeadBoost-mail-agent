# Minimum alerts for the Mailer (issue #20, V6B)

**Status: the checker is tested on fixtures only. It has never run against a hosted Mailer.** The two endpoints it
reads are documented in [OPERATOR_OBSERVABILITY.md](OPERATOR_OBSERVABILITY.md) and the C13 runbook records the worker
one as "PR 4, not yet deployed or observed anywhere" and needing migration 010. Section 6 is the step that turns
"tested on fixtures" into "validated": do it after the rollout and record the result.

The owner-facing table that covers **both** services (including what cannot be observed on the LeadBoost side) is
[`backend/docs/C9_5_ALERTS.md` in LeadBoost-saas](https://github.com/anupamkr1708/LeadBoost-saas/blob/main/backend/docs/C9_5_ALERTS.md).
This page is the Mailer half: the checker, the thresholds and the read-only SQL.

## 1. What exists

`scripts/c95_alert_check.py` — stdlib only, **read-only** (two `GET` requests, plus one optional `POST` to a webhook
you configure), no database connection, no mail. It reads:

| Endpoint | Needs |
|---|---|
| `GET /system/metrics/dispatch` | PR-4 code |
| `GET /system/metrics/worker` | PR-4 code **and migration 010** |

Both are operator-only (`X-System-Operator-Key`). If a deployment lacks them the checker says so and exits 3: that is
the signal "the rollout is not finished", not an outage.

```bash
export C95_OPERATOR_KEY='…'                         # the value of SYSTEM_OPERATOR_API_KEY; read from the environment only
python scripts/c95_alert_check.py --base-url https://<your-api-host>
python scripts/c95_alert_check.py --base-url https://<your-api-host> --state-file "$HOME/.c95_alert_state.json"
# optional: export C95_ALERT_WEBHOOK_URL='https://…'  (Slack-style {"text": …}; sent only when the result is WARN or PAGE)
```

Guards: refuses anything that is not `https://` (the only exception is exactly `http://127.0.0.1`, used by the tests);
refuses a URL with credentials, a query or a fragment; the key is never printed, logged or placed in a webhook message;
a webhook that fails never changes the exit code.

| Exit | Meaning |
|---|---|
| 0 | all OK |
| 1 | WARN |
| 2 | PAGE, **including "the endpoint could not be read"** (network error, timeout, 5xx, invalid JSON after 3 attempts): being blind is itself a page |
| 3 | the checker cannot run: bad arguments, no key, 401/403 (key rejected), 404 (endpoint not in this deployment), 503 (operator auth not configured), or a response whose shape is not the one it knows |

## 2. Alert definitions

| Signal | Source | Threshold | Why this number | First action | Owner |
|---|---|---|---|---|---|
| Ambiguous outcomes | `states.unknown` | **PAGE** at ≥ 1 | `unknown` means a send may or may not have left; it is never retried automatically, so a human must reconcile it. It stays until someone does, so it will re-alert on every run. | Find the message by its Message-ID in the mailbox's *Sent* folder; resolve per [OPERATOR_OBSERVABILITY.md](OPERATOR_OBSERVABILITY.md). Never resend by hand without that check. | owner |
| Expired send leases | `sending.stale_lease_expired` | **WARN** at ≥ 1 | Lease recovery runs every 60 s and the lease is 900 s, so a row past its lease should vanish within about a minute. A non-zero value on a check can be a one-minute transient; if it persists, recovery is not running. | Check the worker heartbeat (below), then worker logs. | owner |
| Ready-to-send queue age | `queue.oldest_ready_to_send_age_seconds` | **WARN** ≥ 300 s, **PAGE** ≥ 900 s | The worker polls every 15 s, so 300 s is about 20 missed polls. 900 s equals the lease length. Both are flags: `--queue-warn-seconds` / `--queue-page-seconds`. | Worker running? SMTP reachable? Mailbox gates? | owner |
| Awaiting-generation queue age | `queue.oldest_awaiting_generation_age_seconds` | same | Same worker, plus the LLM call. | Worker logs; LLM provider status. | owner |
| Worker heartbeat | `summary.fresh`, `summary.heartbeat_status` | **PAGE** when no process is fresh; **WARN** when more than one is | Heartbeat every 30 s, "stale" after 120 s (`WORKER_STALE_AFTER_SECONDS`). Exactly one scheduler process is the design; two means double work. Two fresh processes for a few seconds during a deploy is normal. | Start/restart the worker; for "two", find and stop the extra (the redundant Railway `web` service is a known candidate). | owner |
| Failed dispatches | `outcomes.failed_not_sent` (cumulative) | **WARN** at ≥ 5 new since the previous run (needs `--state-file`) | The endpoint only reports a running total, so a rate needs two samples. Failures include suppressed recipients and `live_sending_disabled`, so some are expected. `--max-failed-delta` changes the 5. | Read the reasons with the SQL in section 3. | owner |

Informational line in every run: `held_and_cancelled_drafts` — see the next section; it is **never** an alert.

## 3. What the endpoint cannot see — and the read-only SQL instead

**Held drafts and their age.** The dispatch endpoint was written before C9.5 and knows six states. `awaiting_approval`
(a held managed reply) and `cancelled` are not among them, so both are counted together in `unrecognized_state_rows`
(a test in `tests/test_c95_alert_check.py` pins this). Consequences: the counter only ever grows (cancelled drafts
accumulate), so alerting on it would be noise, and the age of the oldest held draft is **not available** through the
API. Teaching the endpoint these two states is a production change; it is reported here and not made.

Run in the Mailer database (read-only; this first query returns a count and timestamps only):

```sql
BEGIN READ ONLY;
SELECT count(*)                                                   AS held_drafts,
       min(updated_at)                                            AS oldest_held_since,
       round(extract(epoch FROM (now() - min(updated_at))) / 3600.0, 1) AS oldest_hours
FROM external_dispatches
WHERE state = 'awaiting_approval';
COMMIT;
```

`updated_at` is written when the draft is held (`followup/work_claiming.py`, the hold transition); nothing else writes an
`awaiting_approval` row until it is released or cancelled, but that is a reading of the code, not a guarantee. A held
draft never expires (documented limitation). **Suggested threshold: 24 hours** — an approval that waits longer than a
working day usually means nobody is looking; the number is a starting point, not a measured value.

**Failed dispatches in a window, with reasons.** An SMTP refusal message can contain the recipient's address, so the query
masks anything that looks like one; still read the output before pasting it anywhere.

```sql
BEGIN READ ONLY;
SELECT left(regexp_replace(split_part(error_message, ':', 1),
            '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+', '<addr>', 'g'), 60) AS reason_class,
       count(*)
FROM external_dispatches
WHERE state = 'failed' AND updated_at > now() - interval '24 hours'
GROUP BY 1 ORDER BY 2 DESC;
COMMIT;
```

**Possible bounces seen as inbound mail** (see [BOUNCE_HANDLING_MEMO.md](BOUNCE_HANDLING_MEMO.md)): counts only.

```sql
BEGIN READ ONLY;
SELECT reason, count(*) FROM unmatched_inbound_messages
WHERE resolved_at IS NULL
  AND (lower(from_email) LIKE 'mailer-daemon@%' OR lower(from_email) LIKE 'postmaster@%')
GROUP BY reason;
COMMIT;
```

## 4. Who gets notified — a decision for the owner

| Option | Cost | Trade-off |
|---|---|---|
| A. A scheduled GitHub Actions run of the checker, using its failure e-mail | none | Free and already read by the owner; schedules can lag by minutes and are paused after 60 days of repository inactivity. The workflow lives only as an example ([`docs/examples/c95-alert-check.workflow.example`](examples/c95-alert-check.workflow.example)); copying it into `.github/workflows/` needs a token with Workflows permission and is **not** done here. |
| B. `cron` on a machine that is always on, with `C95_ALERT_WEBHOOK_URL` to a chat channel | a machine | More timely; the machine is one more thing to keep alive. |
| C. A hosted uptime/cron monitor calling a small wrapper | usually free tier | Third party holds a webhook (never give one the operator key). |

**Cheapest viable recommendation: A**, run every 15 minutes, `--state-file` omitted (the Actions runner has no
persistent disk; the failed-dispatch delta then stays "not evaluated" and the 24-hour SQL above covers it by hand) —
or B if a failed-dispatch delta is wanted. The notified person is the owner; there is no on-call rotation.
*Decision pending.*

## 5. Limits you should know

* A stateless check cannot tell a one-minute transient from a persistent condition; that is why `stale_lease_expired`
  and "two workers" are WARN, not PAGE.
* Thresholds were derived from the configured intervals, not from observed production traffic (there is none yet).
  Revisit after the first week of real use.
* The checker does not look at the inbound endpoint, cycle outcomes (`last_outcome`) or the API's own health. `GET /health`
  is a separate check and is not covered here.

## 6. Validate after the rollout (not yet done)

After the Mailer code with PR 4 and migration 010 is live (the runbook's `--status` shows 010 applied):

1. Run the checker once by hand with a fresh key in the environment. Expected: exit 0 when the worker is up and the
   queue is empty. **Exit 3 with a 404 means the PR-4 code is not deployed; exit 3 with a 503 means
   `SYSTEM_OPERATOR_API_KEY` is not set on the API.**
2. Stop the worker for about three minutes (a pause the runbook already describes) and run again: expect **PAGE**
   (`no fresh worker heartbeat`). Start it and confirm OK. This proves the alert can fire.
3. Paste the two outputs (they contain no secrets) into the hosted acceptance record.

Until step 2 has been done, treat the heartbeat alert as unproven.
