# docs/archive/

Historical engineering record of the DOLFINx port. Everything here is
preserved **unedited** except a prepended banner:

> **ARCHIVED (2026-07-29).** Historical record of the porting process;
> statements reflect their writing date. Current truth: docs/README.md.

Read chronologically, not as current status: dates matter, and later
files may correct earlier ones inline without this banner being updated.

## Retired entry points

- `HANDOVER.md` — former top-level entry point; content since split into
  `docs/testing.md`, `AGENTS.md`, `docs/performance.md`, `docs/SUPPORTED.md`.

## Correction-bearing audits

- `master-pixi-parity-manifest.md`, `interface-audit.md`, `porting_map.md`
  — parity/interface audits, each carrying a dated correction for a claim
  that went stale.
- `owner-porting-checklist.md` — owner sign-off checklist (its generated
  PDF was deleted; regenerable, kept in git history).

## Chronological engineering evidence

- `transition-notes.org`, `plan.org`, `todo.org`, `failingtests.org`,
  `dev-dolfinx-README.md`, `agents-progress-log.md` — day-to-day working
  notes and logs from the porting process.

## Completed plans and specs

- `plans/` — 7 completed implementation plans.
- `specs/` — 5 completed design specs.

## Pre-pixi era (kept in place, not moved here)

- `../../install/` — documents the pre-pixi/container era. (`../../binder/` is
  current: it builds the Binder image for `main`.)
