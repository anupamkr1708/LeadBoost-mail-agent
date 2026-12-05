# Local operational measurements (Mailer database)

`scripts/c95_ops_measure.py` answers a few operating questions from the Mailer database without changing it, adding
instrumentation or adding schema. It is a local, read-only tool for a disposable or restored copy; it is not
monitoring, and a number it prints is a measurement of that database over that window, not a service level.

## Run it (WSL, against the Docker PostgreSQL on your machine, never Supabase)

```bash
source /mnt/g/DEV/verification/c95-v3-baseline/env2.sh            # sets PG_PORT, PG_PW, MAILER_PY
cd "$MAILER_V6C"                                                   # the V6C worktree (defined by env_v6c.sh)
export OPS_DB_URL="postgresql://postgres:${PG_PW}@127.0.0.1:${PG_PORT}/mailer_agent_test"   # your local database
PATH="$(dirname "$MAILER_PY"):$PATH" python scripts/c95_ops_measure.py --window-hours 24 --out-dir "$HOME/ops-out-mailer"
unset OPS_DB_URL
```

The URL is read from the environment only (a URL on the command line lands in shell history). The runner refuses any
PostgreSQL host that is not loopback or a unix socket unless `--allow-remote` is passed, so a Supabase URL left in the
environment cannot be hit by accident. Options: `--since/--until` (ISO instants; the window is `[since, until)`),
`--window-hours` (default 24, ending at `--now`), `--now` (fix the clock for a reproducible run), `--min-n` (default 20),
`--max-rows` (cap per latency query, default 200000; truncation is reported), `--out-dir` (writes `ops_report.json` and
`ops_report.md`, which ends with a hand-filled notes section).

Use one PostgreSQL host, in the authority or the host query parameter. Hostless URLs use PGHOST when set,
otherwise 127.0.0.1. To use a Unix socket, specify its directory explicitly. Service and hostaddr overrides
and multi-host lists are unsupported. The runner supplies the validated host to the driver.

Inbound storage throughput counts inbound Message rows created in the window, including later correlations.
The unmatched share counts each arrival at its first recording: a retained unmatched identity belongs to
the window of retention; its subsequent Message with the same mailbox and Message-ID adds no second arrival.

**Read-only protection.** PostgreSQL: `default_transaction_read_only=on`, a 30 s `statement_timeout`, and `SET TRANSACTION
READ ONLY` on every connection. SQLite: the file is opened `mode=ro` with `PRAGMA query_only=ON`. A test attempts a
DELETE and a CREATE on each dialect and checks the file hash is unchanged. For a stronger guarantee on a real server use
a role that only has `SELECT` (granting it is your decision; nothing here creates one).

**Output.** Counts, ages, fixed state labels and timestamps only. No free-text column is selected, and a test seeds a
canary string in every text column and checks it never appears in the report. The URL and file path are not printed.

## Definitions

Gauges are as of `now` and ignore the window. Rates and latencies use a **creation cohort**: rows whose `created_at` is in
the window. Rows still in flight at `now` are excluded from every share (right-censored), so recent windows look better than
they are until the work finishes. Percentiles are nearest-rank, computed locally, and withheld below `--min-n` observations.
Naive timestamps are read as UTC. A negative duration or a missing timestamp is excluded and counted in `excluded`.

| Metric | Kind | Population | Origin → end | Denominator | Unit |
|---|---|---|---|---|---|
| `dispatch_backlog_gauge` | gauge | every `external_dispatches` row by current state | oldest `created_at` (`claimed_at` for `sending`) → now | none | count, seconds |
| `worker_health_gauge` | gauge | `worker_runtime_status` rows with `stopped_at` NULL; `worker_cycle_status` | `heartbeat_at`, `last_cycle_at` → now | none | seconds, count |
| `unmatched_inbound_open_gauge` | gauge | `unmatched_inbound_messages` with `resolved_at` NULL | `created_at` → now | none | count, seconds |
| `dispatch_cohort_outcomes` | rate | dispatches created in the window (accepted by the API, **not** sent) | state now | resolved = sent+failed+unknown | share, counts |
| `latency_created_to_sent_proxy` | latency | `sent` rows in the cohort, `content_approval_required` false/NULL | `created_at` → `updated_at` | n observations | seconds |
| `latency_approved_to_sent_proxy` | latency | `sent` rows in the cohort with `approved_at` set | `approved_at` → `updated_at` | n observations | seconds |
| `inbound_volume` | rate | stored inbound `messages` and new unmatched rows in the window | `created_at` (when stored) | window hours; arrivals | count, per hour |

What the labels mean: `sent` is SMTP acceptance; `failed` includes sends refused because live sending was disabled, so it is
not "SMTP attempted and rejected"; `unknown` has no reconciliation marker, so the oldest unknown row may long since have
been resolved by an operator; a fresh heartbeat is not a successful cycle, and a successful cycle is not SMTP acceptance.
The `updated_at` end time is a **proxy**: there is no `sent_at`, and any later write to the row moves `updated_at`, so the
latency can only be overstated.

## Reported as unsupported (and what each would need)

| Measurement | Why not | Would need |
|---|---|---|
| Queue wait (created → claimed) | `claimed_at` is cleared when the worker writes a terminal state | a claim/start timestamp that survives completion |
| Retries per dispatch | no attempt counter | an attempts column or an append-only attempt log |
| Exact sent time | no `sent_at` | a `sent_at` column |
| Historical heartbeat gaps | `heartbeat_at` and cycle columns are overwritten in place | an append-only heartbeat/cycle history |
| Delivery / bounce rate | bounces and inbox delivery are not observed | bounce ingestion (separate decision) |
| Cost per completed workflow | no token, model, price or attribution columns | persisted usage per generation plus a dated price table |

Each of these is a schema or instrumentation change. None is made here; any would be a separately reviewed change with a
backfill, compatibility and rollback plan and PostgreSQL tests.

## Tests and what they show

`tests/test_c95_ops_measure.py` (SQLite, runs by default) and `tests/test_c95_ops_measure_postgres.py` (opt-in,
`integration` + `postgres`, needs `OPS_MEASURE_PG_ADMIN_URL`) load the same 44-row synthetic fixture with known answers:
nulls, a negative duration, rows at the window edges, an empty database and an empty window, a below-minimum sample
(withheld, then reported with `--min-n 5`), and the refusals. Timings in those tests and in the sample report are
**fixture demonstrations** of the arithmetic, not performance results.
