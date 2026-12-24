# docs/

Three reading paths through the DOLFINx-port documentation, depending on
what you need.

## Using finmag

1. [../README.md](../README.md) — what this is, install in 60 seconds.
2. [../dolfinx-transition.md](../dolfinx-transition.md) — the port story:
   versions, tags, limitations.
3. [SUPPORTED.md](SUPPORTED.md) — what is supported today, and to what
   tolerance.
4. [INSTALL.md](INSTALL.md) — pixi install steps, quickstart.
5. [periodic-boundaries.md](periodic-boundaries.md) — `pbc=` and tiles, and what
   changed from older versions.
6. [normal-modes.md](normal-modes.md) — eigenmodes, ringdown, and which parts of a
   sample resonate.
7. [performance.md](performance.md#demag-solvers-compared-2026-12-24) — which demag
   solver to use.

## Contributing code

1. [../CONTRIBUTING.md](../CONTRIBUTING.md) — pixi environment, test lanes,
   how to add a test/feature.
2. [../AGENTS.md](../AGENTS.md) — repo conventions for agentic/automated
   work.
3. `testing.md` — CI tiers, the inventory lane, how to run everything
   locally (arrives with the restructure).
4. [capability-status.md](capability-status.md) —
   feature-by-feature port status matrix.

## Owner decisions

1. `decisions.md` — what we chose during the port, and why (arrives with
   the restructure).
2. `performance.md` — what is slow, and the plan for it (arrives with the
   restructure).
3. [acceptance-register.md](acceptance-register.md)
   — disposition of every known master/DOLFINx difference.
4. [plans/2026-07-28-post-sr1-performance.md](plans/2026-07-28-post-sr1-performance.md)
   — the post-SR1 performance plan.
5. [plans/2026-12-21-macos-arm64.md](plans/2026-12-21-macos-arm64.md)
   — the macOS (Apple Silicon) port, and fixes from it that must reach `main`.
6. [plans/2026-12-24-touching-tiles-and-periodic-fmm.md](plans/2026-12-24-touching-tiles-and-periodic-fmm.md)
   — why touching tiles fail, a tested kernel patch, and periodic demag with the FMM.

## Historical record

[archive/](archive/README.md) — superseded and completed material,
preserved unedited.
