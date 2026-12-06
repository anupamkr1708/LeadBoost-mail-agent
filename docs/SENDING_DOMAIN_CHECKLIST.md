# Sending-domain checklist (issue #20, V6B)

**What I cannot know:** your sending domain, which mail provider hosts the mailbox, your DNS host, or what is already
published. `FACTS: DOMAIN` was **not supplied**, so everything below is generic, and every value is a placeholder you read
at the prompt (`read -r -p`) — nothing is guessed. No command here sends mail.

## 0. How the Mailer sends (so you know whose DNS matters)

The Mailer sends **through each connected mailbox's own SMTP account** (`mailboxes.smtp_host`, `smtp_username`, an
encrypted password). The `From:` header and the `Message-ID` domain are that mailbox's address (`external_dispatch_worker.py`
sets `from_email=mailbox.email_address`; `mail/sender.py` mints the Message-ID on that domain). So:

* **The domain that must authenticate is the mailbox address's domain**, and the provider that runs the mailbox signs (DKIM)
  and relays it. Your SPF record must authorise *that provider*, not the Mailer's host.
* The Render/Railway host never appears as the sending IP (as long as each mailbox's SMTP host is its own provider, not a server you run), so nothing
  about the Mailer's hosting IP needs SPF. (Railway's outbound SMTP port being restricted on the Limited Trial is a
  separate, unverified problem: `docs/DEPLOYMENT.md` ~17.)
* No `List-Unsubscribe` header or footer is added by the Mailer (`mail/sender.py` ~180–191 sets only `Subject`, `From`,
  `To`, `Message-ID`, optional `Reply-To`, `In-Reply-To`, `References`); see
  [OPTOUT_SUPPRESSION_TRACE.md](OPTOUT_SUPPRESSION_TRACE.md) G7.

## 1. Records to publish (the provider's admin console gives the exact values)

| Record | Purpose | Check |
|---|---|---|
| **SPF** — one TXT at the domain beginning `v=spf1`, listing your mail provider's include, ending `~all` (or `-all` once stable). **Only one** SPF record per domain; more than 10 DNS lookups invalidates it | authorises who may send for the domain | §2 |
| **DKIM** — a TXT (or CNAMEs) at `<selector>._domainkey.<domain>`; turn signing **on** in the provider console. Use a **2048-bit** key if offered (Gmail requires at least 1024) | the signature receivers verify | §2 |
| **DMARC** — TXT at `_dmarc.<domain>`; start with `v=DMARC1; p=none; rua=mailto:<a mailbox you read>` | policy and reports; `p=none` is enough to start, tighten only after reports are clean | §2 |
| **PTR / reverse DNS** of the sending IP | provider-managed when you send through Google/Microsoft; only yours if you run your own server | provider |

Alignment (what DMARC actually checks): the domain in `From:` must match the domain that passed SPF **or** the domain in
the DKIM signature. Sending a mailbox `you@yourdomain.com` through that mailbox's own provider with DKIM on normally aligns.

## 2. Verify from your terminal (read-only DNS queries)

```bash
read -r -p "Sending domain (e.g. example.com): " D
read -r -p "DKIM selector from your provider (e.g. google, selector1): " SEL
dig +short TXT "$D"                         | grep -i 'v=spf1'    # exactly ONE line expected
dig +short TXT "${SEL}._domainkey.${D}"                           # a v=DKIM1; k=rsa; p=... value (or a CNAME to the provider)
dig +short TXT "_dmarc.${D}"                                      # v=DMARC1; p=none; rua=mailto:...
dig +short MX  "$D"                                               # where inbound mail for the domain goes
```

Expected: one SPF line naming your provider; a DKIM record at your selector; one DMARC line. **Stop** if SPF shows two lines
or none, or DKIM is empty: fix DNS (allow for propagation) before sending anything.

## 3. Verify alignment from a real message (the decisive test)

After the **controlled acceptance** send (the smoke test, to your own second mailbox), open the received message's full
headers ("Show original" in Gmail) and look for the `Authentication-Results` header:

* `spf=pass` and `dkim=pass` and `dmarc=pass`.
* `header.from=` is your domain; `header.d=` (DKIM) or `smtp.mailfrom=` (SPF) is the same domain (or a subdomain).
* Record the three result words (no addresses) in the hosted acceptance record. **Any `fail` or `softfail` blocks real volume.**

## 4. Mailbox-provider expectations (checked 2026-11-30; re-read before relying)

Google's sender guidelines (<https://support.google.com/mail/answer/81126>) say, in summary: all senders to Gmail need SPF or
DKIM with TLS; senders of **5,000 or more messages a day** to Gmail must have SPF, DKIM **and** DMARC, aligned `From:`, and
one-click unsubscribe for marketing mail; user-reported spam should stay under 0.1% and never reach 0.3% (Postmaster Tools).
At the volumes planned here (tens a day) the bulk-sender rules do not formally apply, but SPF/DKIM do, and DMARC is
recommended. Microsoft and Yahoo publish their own rules — **not checked here**.

## 5. Warm-up and volume ramp (conventional practice, not measured on this system)

There is **no per-mailbox daily or hourly cap in the Mailer's integration path** (searched the code: none). The only throttle
there is the worker's `EXTERNAL_DISPATCH_MAX_PER_CYCLE=5` per 15-second poll, i.e. a ceiling of about 20 a minute per worker,
which is far too fast for a new domain.

LeadBoost has per-organisation limits (`organization_outreach_policies`: `daily_send_limit`, `hourly_send_limit`, a UTC sending
window, `is_paused`; `application/services/outreach_service.py` `_evaluate_automatic_policy`), but they decide only whether an
**automatic-mode** action may be auto-approved. They are `NULL` (no limit) by default, automatic sending is off by default, and
**manual approvals are not rate-limited at all**. So for the first weeks **the ramp is enforced by how many drafts you approve**,
not by the system; set the LeadBoost limits only if you later enable automatic mode.

| Stage | Volume (suggested) | Gate to move on |
|---|---|---|
| 0. Controlled acceptance | 1–2 messages to your own two mailboxes | §3 shows pass/pass/pass; threading verified |
| 1. First real week | ≤ 10 a day, to real, individually checked prospects | no bounces; no spam complaints; replies arrive and thread |
| 2. Weeks 2–3 | double every few days, ≤ 30–40 a day | bounce rate stays low (see [BOUNCE_HANDLING_MEMO.md](BOUNCE_HANDLING_MEMO.md)); the weekly checks are clean |
| 3. After | grow ≤ ~50% a week, staying well under your mailbox provider's documented daily limit (look it up for *your* plan) | stop and investigate on any rise in bounces |

Stop immediately if you see: a 4.7.x / 5.7.x rejection mentioning authentication or reputation, several bounces in a row,
or a spam complaint. An existing, long-used mailbox ramps faster than a brand-new domain; these numbers are a cautious default.

## 6. Mapping to the real switches

| Switch | Where | Rule for the ramp |
|---|---|---|
| `LIVE_SENDING_ENABLED` | worker (`docs/DEPLOYMENT.md` table) | `true` on the **worker only**, only for the controlled acceptance, then real volume once §3 passes. **`false` is not a pause**: a claimed dispatch is failed (`live_sending_disabled`) and queued work is lost — see the runbook |
| `AUTO_REPLY_ENABLED` | worker, native campaigns only | leave `false`: integration contacts never get auto-replies |
| Mailbox gates | `external_dispatch_worker.py` `_load_active_mailbox` | a dispatch is refused unless it names a mailbox that exists in the organisation and is `ACTIVE`; set a mailbox non-active to stop one identity |
| Human approval (C9.5) | managed replies | every managed reply is read and approved before sending: the natural volume brake in the first weeks (LeadBoost's send limits do not apply to manual approvals) |
| Suppression | `suppression_list` | confirm [OPTOUT_SUPPRESSION_TRACE.md](OPTOUT_SUPPRESSION_TRACE.md) section 4 (open cases) is understood before opening volume |

## 7. Open items for you

DNS provider and mailbox provider (unknown), the domain (unknown), whether outbound SMTP works from the Railway worker
(unverified), and whether an unsubscribe line should be added to generated mail (a product decision; no code is changed here).
