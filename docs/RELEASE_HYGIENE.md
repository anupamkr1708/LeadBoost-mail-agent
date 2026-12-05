# Release hygiene

What is pinned, what floats, how updates arrive, and how tags are created. Numbers come from the files at Mailer
`ba1ad9de…` or from a fresh resolution that was actually run.

## What is pinned today

| Input | State |
|---|---|
| `requirements.txt` | **Ranges only**: 18 declared lines, 0 exact pins. Runtime and test packages share the file. |
| Python | 3.12 in CI (`actions/setup-python@v5`) and `.python-version`. |
| CI runners | `ubuntu-24.04`; action versions are major tags (`@v4`, `@v5`). |
| Container image | None: this repository has no Dockerfile (Render builds from `render.yaml`). |

A fresh install therefore floats inside the ranges. Run once on 2026-12-03 in a sandbox (Linux x86-64, Python 3.12.3):
47 packages, `pip check` clean; for example fastapi 0.114.2 (cap `<0.115`), SQLAlchemy 2.1.9, pydantic 2.14.4,
cryptography 46.0.7, pytest 7.4.4. This says nothing about your machine, CI or Render.

## Dependabot

`.github/dependabot.yml`: weekly, Monday 06:00 Asia/Kolkata; pip grouped (minor+patch), at most 2 open PRs; GitHub
Actions grouped, at most 1. `tests/test_dependabot_config.py` checks structure only; GitHub validates the file when pushed.
Dependabot pull requests run the normal four CI jobs; a person still decides whether to merge.

## Smallest reproducibility improvement (recommendation, not applied)

A `constraints.txt` generated with `pip freeze` from an environment whose suite passed, used as
`pip install -r requirements.txt -c constraints.txt` in CI and the Render build. No new package manager, and
`requirements.txt` stays as is. Not applied here because it changes CI and the Render build command.

## Tags

No tag exists (`git ls-remote --tags origin` printed nothing on 2026-12-03).

| Tag (suggested) | Mailer commit | Meaning |
|---|---|---|
| `c95-managed-reply-2026-11-23` | `ec8dd1a81017f341181dbb564ffa9e6b31f69902` (PR #30) | C9.5 feature target; the SaaS CI pin |
| `c95-ops-baseline-2026-12-03` | `ba1ad9de1fd03241ee8b16b9ca6661d91efb04f9` (PR #32) | V6B operational baseline: same runtime plus harnesses, checker, docs, tests |

```bash
git fetch origin
git ls-remote --tags origin 'refs/tags/c95-*'          # must print nothing; if it prints a line, STOP
git cat-file -t <full-commit-id>                        # must print: commit
git merge-base --is-ancestor <full-commit-id> origin/main && echo "on main"
git tag -a c95-managed-reply-2026-11-23 <full-commit-id> -m "C9.5 managed-reply feature target"
git push origin refs/tags/c95-managed-reply-2026-11-23   # one named tag; never --tags, never -f
```

The V6B baseline is `ba1ad9de…` and its tree equals the reviewed fix `06d988de…`, not the earlier `de702feb…` tree
that the frozen V6B harness expects. Do not move or recreate a tag; use a new name.
