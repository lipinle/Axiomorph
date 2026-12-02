# Axiomorph roadmap

**Updated 2026-12-02.** This branch is an older source baseline with an updated project landing page. The current implementation and authoritative roadmap are on [automation/axiomorph-24h](https://github.com/lipinle/Axiomorph/blob/automation/axiomorph-24h/ROADMAP.md). This documentation-only update does not merge development code into main.

| Stage | Active development status |
| --- | --- |
| Tensor engine and workspace | Implemented; prior validation passed |
| Explorer, NPY/NPZ and linear algebra | Implemented in preview scope |
| Candidate validation | 20/20 shards passed cumulatively across revisions |
| Linux AppImage | Built successfully; initial Mint smoke test passed |
| Numerical extension | 19 additional tensor functions; all five targeted checks passed |
| Alpha acceptance | Remaining manual tests and packaging of the new source; not released |

See [current validation details and next work](https://github.com/lipinle/Axiomorph/blob/automation/axiomorph-24h/ROADMAP.md) and [the earlier historical log](https://github.com/lipinle/Axiomorph/blob/automation/axiomorph-24h/docs/development-history.md). Do not treat inherited GridCraft release instructions or old branch source as the current Axiomorph preview.

## Original main-branch plan (historical)

# Axiomorph roadmap

Goal: a focused scientific spreadsheet for mathematics and coordinated tensor calculations, built on the inherited Rust engine. Keep the first release small.

| Stage | Scope | Acceptance |
| --- | --- | --- |
| 0 — Independence | Remove restricted marks and upstream product promotion; preserve licenses; separate app identity, preferences, updates and release infrastructure | No upstream branding in distributed UI or packages; no shared updater or settings writes; Linux build verified |
| 1 — Baseline | Establish reproducible Linux builds and regression tests; simplify interface via feature visibility before deleting code | Existing formulas and workbook round trips pass; no regressions in the core spreadsheet |
| 2 — Three-file workspace | Define actual file formats and roles; open, validate and link three files with explicit permissions and dependency tracking | A representative three-file calculation updates correctly and reports missing files and cycles |
| 3 — Tensor MVP | Add shape-aware numeric arrays, indexing, reshape, elementwise operations and contraction using established Rust libraries | Known numerical examples pass; invalid shapes return explicit errors |
| 4 — Optimization | Profile representative calculations; reduce unnecessary allocations and parallelize measured hotspots | Reproducible before/after timings and numerical accuracy checks |
| 5 — Preview | Independent artwork, package identity and Linux AppImage; test installation and removal alongside upstream | No collisions with upstream binaries or user data; documented limitations |

## Non-goals for the first release

GPU computing, machine learning, rewriting the spreadsheet engine, a new file format, office-suite parity and a full cross-platform release pipeline.

The roles and formats of the three files are not yet specified. Do not invent a mandatory data/model/output arrangement before confirming a representative workflow.

Upstream technical documentation remains available in `docs/` and the original project history; it describes inherited behavior, not necessarily Axiomorph features.

## Current status

Initial branding and documentation cleanup. Runtime identity, remaining UI strings, release infrastructure, independent artwork and build verification must be completed before distribution.

**Maintainer validation rule:** Every Batch Validation includes Build, regression tests, Rustfmt (`cargo fmt --all -- --check`) and strict Clippy (`cargo clippy --locked --all-targets -- -D warnings`). Run them together, not on each development commit. Fix findings in consolidated batches. On scientific-scope, the explicit validation marker also requests CPU benchmarks and supersedes an older run on that branch if one is still active.
