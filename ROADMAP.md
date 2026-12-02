# Axiomorph roadmap

**Updated 2026-12-02 — Linux-first scientific spreadsheet.** This is the current project plan; [development history](docs/development-history.md) preserves earlier checkpoints, including statements that were correct only at the time.

| Phase | Scope | Current status |
| --- | --- | --- |
| 1–10 | Tensor engine, worksheet integration, linked workbooks, performance and GC | Prior validation passed |
| 11–12 | Persistence, links and bounded background calculation | Implemented; validation passed within tested scope |
| 13–15 | Explorer UX, NumPy files and scientific previews | Implemented; regression checks passed |
| 16 | Advanced linear algebra and einsum | Implemented in finite CPU scope; eigen/ellipsis deferred |
| 17 | Fork identity | Linux runtime and independent preview packaging; inherited platform assets remain |
| 18 | Final candidate validation | 20/20 cumulative successful shards across corrective revisions |
| 19 | Linux AppImage and Alpha acceptance | AppImage built; Mint startup and large tensor smoke tests passed; remaining manual acceptance |
| Follow-up | 19 new tensor worksheet functions | Five targeted validation shards passed; not yet included in distributed preview |

## Verification and artifacts

- Initial full matrix: [46869634393](https://github.com/lipinle/Axiomorph/actions/runs/46869634393), 15/20.
- Corrective checks: [46873987316](https://github.com/lipinle/Axiomorph/actions/runs/46873987316), [46876688085](https://github.com/lipinle/Axiomorph/actions/runs/46876688085), [46878181580](https://github.com/lipinle/Axiomorph/actions/runs/46878181580). All 20 checks have passed cumulatively, not in a single final-revision full run.
- Preview packaging: [46881209588](https://github.com/lipinle/Axiomorph/actions/runs/46881209588), success. [Temporary artifact](https://github.com/lipinle/Axiomorph/actions/runs/46881209588/artifacts/15603549096).
- Mathematical additions: [46898191522](https://github.com/lipinle/Axiomorph/actions/runs/46898191522), success: tensor tests, calculation regression, formula regression, Clippy core, Rustfmt. Source commit 3ba66c5; no new package yet.

## Mint acceptance

Observed on the maintainer's test machine: launch succeeded; four dense tensors totaling 5.26 million elements were created; 4 million ones summed to 4,000,000. Reported process RAM rose from 321 MiB at the first small tensor to 361 MiB with all four; swap stayed unused. Closing and restarting the process reclaimed memory. These are manual observations, not a controlled benchmark or proof of in-process GC.

Remaining: explorer interaction, NPY/NPZ round trips, native JSON save/reopen, undo/redo and repeated allocation/reclamation within the same process; package the new validated source before Alpha review.

## Next work

1. Complete foundation hardening and consolidated validation before preparing a corrected Linux preview.
2. Complete Linux manual acceptance, including existing numerical, persistence, GC and cancellation behavior.
3. Keep any tensor cell readability fixes display-only; no new mathematical functionality or GPU dependencies during feature freeze.
4. Document extension contracts and remaining risks, then enter maintenance only after maintainer acceptance.

Keep Linux-first development on the separate branch. Do not merge external PRs, publish tags/releases, or invoke inherited packaging workflows without maintainer approval. Run consolidated checks for functional batches and retry only affected shards. Preserve upstream attribution.

## Main integration checkpoint

The maintainer authorized merging the reviewed development source and updated documentation into main. The 19-function extension passed targeted validation at 3ba66c5; subsequent development edits were documentation only. The merge preserves both branch histories and uses the newer development versions of the overlapping documentation and batch workflow. No fresh full-matrix run, new AppImage, Alpha publication, or tag is implied. Continue future implementation on a separate development branch.

## Feature freeze and foundation hardening

Maintainer direction: stop adding mathematical features. Prioritize a reliable, reusable foundation for downstream forks; maintain correctness, performance and security. Work on `hardening/feature-freeze` from the integrated main checkpoint. Do not trigger Actions before the planned consolidated validation or merge without review.

First hardening batch (source only): synchronize the explicit GC function allowlist with the existing 49 registered tensor functions; preserve fail-closed handling of unknown formulas. Add repeated in-process weak-reference reclamation regression. Make multi-reference imports atomic on pool budget failure, bound deserialized rank and reject invalid digest keys before decoding payloads. Add regressions for these cases. All changes remain unvalidated until batch checks; no new feature or dependency.

Remaining acceptance: native save/reopen and failed-write preservation; background cancellation and repeated same-process allocation; review numerical accuracy and resource limits; dependency and parser audits; stable extension contract and developer guidance. Do not claim production stability before acceptance.

Second hardening batch (source only): native tensor deserialization now charges remaining workbook element budget as the bit sequence is read, with shape-first early preflight, order-independent decoding, duplicate-field rejection and fallible vector growth. Refuse tensor-bearing native documents without worksheets on save/open rather than discard their pool. Add budget and signed-zero regressions plus actual native file save/reopen and occupied-temp failure preservation tests. The outer native format reader and whole-process RSS remain separate review items. No workflow invoked; pending consolidated validation.

Third hardening batch (source only): compensated scalar/axis reductions, trace without diagonal allocation, compensated general einsum reduction, subnormal-preserving mean with bounded overflow fallback, and normalized large positive slice strides before ndarray. Add cancellation, subnormal, overflow and maximum-stride regression tests. Numerical changes may alter previously rounded results; no change to AXT2 format, public signatures or dependencies. Performance and correctness checks remain pending. No Actions dispatch.

Fourth hardening batch (source only): finalize full background recalculation in the worker with captured tensor pins, conservative reachability GC and output-budget recheck. Reject stale publication if trust or session pins changed or macro debugging is active. Keep cooperative cancellation and private single-thread Rayon behavior; cancellation cannot interrupt every individual numerical kernel immediately. Add deterministic stale-trust and worker GC/pin/source-isolation regressions. No new features or dependencies; pending consolidated validation, no Actions dispatch.

Fifth hardening batch (source only): stream NPY/NPZ payload decoding in 8 KiB chunks after validating header, exact declared byte length and remaining element budget. Remove the full-size decompressed NPZ entry copy; retain finite-only values, EOF/CRC verification and all existing archive restrictions. Add early-rejection, truncated/excess payload, aggregate-budget and multi-chunk signed-zero/subnormal regressions. No new dependency or format change; no Actions dispatch. Runtime memory/performance measurements and regression validation are pending.

Sixth hardening batch (source only): reserve existing kernel plus output/hash work before allocating known-size FULL, IDENTITY, BROADCAST, unary, binary, MATMUL and einsum results. Charge bounded legacy-envelope decoding and additional mean passes, and replace recursive singleton-array unwrapping with a bounded loop. Existing per-cell budgets are still estimates, not wall-clock or global workbook limits; some formulas may now refuse earlier. Add deterministic limited-work and domain-error ordering regression tests. No new dependencies or features; no Actions dispatch.

Brand cleanup (first batch): remove seven upstream screenshots and four legacy macOS DMG art/layout/generator files; preserve historical credits, original licenses and NOTICE. Remove selected misleading upstream developer names and project URLs from application metadata. Legacy icon derivatives and packaging identities still need migration before non-Linux release. No Actions dispatch; packaging checks pending.

Seventh hardening batch (source only): cache the TensorStore logical element charge with the index under a single mutex; update on insertion, atomic import and sweep; recover the derived counter after mutex poisoning. Logical payload size becomes an O(1) lookup, including background input/output budget checks. Unknown AXT2 runtime pins and malformed nonlegacy pins disable GC rather than silently dropping roots. Add tests for deduplication, concurrent insertion, poison recovery, import/clone/serialization accounting and missing pins. No feature or dependency changes; no Actions dispatch. Compilation, strict lints, GC behavior and performance remain pending consolidated validation.

Eighth hardening batch (source only): verify that a persistent destination link's exact snapshot payload exists before accepting its binding or refreshing. Undo/redo discard session bindings that no longer match restored destination records; restoring an inert link with redo cannot resurrect its revoked automatic-refresh authorization. Keep unrelated workbook bindings and intact destination bindings. Add regression coverage for lost payloads and undo/redo consent. No new features/dependencies, no Actions dispatch; native and wasm compilation and regression checks remain pending.

Ninth hardening batch (targeted dependency review; source only): update only the locked webpki-root-certs package from 1.0.9 to 1.0.10 for the published trust-store advisory. Both versions' registry metadata and identical dependency lists were checked; no manifest or feature changes. Record source-pin inventory, targeted advisory results, build and workflow trust boundaries and remaining security gates in [dependency security review](docs/dependency-security-review.md). Remove superseded feature-expansion tasks from the current roadmap. Full RustSec audit, Cargo resolution, compiler and consolidated validation are still pending; no Actions requested.

Tenth hardening batch (targeted parser changes; source only): validate NPZ local headers against the central directory before decoding any tensor using the existing zip dependency's consistency check; add a NumPy 2.3.5-generated big-endian ZIP64-local-header golden fixture, all truncated prefixes and local-name/CRC/payload mutations. Skip closing-parenthesis retries for over-limit formula text and enforce the existing 255-argument cap before parsing the next argument. No feature or dependency changes. Deterministic regression coverage is not a full fuzz campaign. XLSX uses two inherited package readers with separate budgets; review aggregate accounting alongside native persistence. Existing long binary formula chains and XML compatibility recovery remain audit items. Compiler, Rustfmt, strict Clippy, ZIP64 compatibility and tests remain pending consolidated validation; no Actions requested.

Eleventh hardening batch (targeted native file integrity; source only): verified the pinned craft-gridcraft-format reader calls serde_json::from_slice directly, so native tensor deserialization does not go through an intermediate whole-document Value. Its write_with_kept path still materializes a full Value when retaining newer macros; this is a residual peak-memory review item. Restore an ordinary sheetless workbook's required sheet without resetting its other metadata; tensor-bearing sheetless workbooks remain refused. Reject nonregular save destinations, including dangling symlinks, and propagate metadata errors instead of treating them as absence. Recheck destination identity/metadata before rename and clean up on detected changes. This is a best-effort check, not atomic compare-and-swap or a guarantee against hostile concurrent parent-directory replacement. Existing overwrite and unsupported-flush behavior remain; directory fsync is best effort. Add regressions for malformed/trailing native JSON, metadata retention, destination symlinks, concurrent-change detection and no-clobber export. No new dependencies or features; crash durability, autosave/recovery, multi-step history, platform compilation, tests and strict lints remain pending. No Actions requested.

Twelfth hardening batch (targeted numerical correctness; source only): use scaled compensated squared-sum Frobenius norm rather than repeated hypot at the original scale, retaining aggregate subnormal contributions and rejecting nonfinite results; charge both scans. Check all upper-triangular LU factor entries for finiteness before solve. Use compensated summation for pseudoinverse reconstruction and preserve positive singular values at a zero relative cutoff even if their ratio underflows; positive cutoffs keep the existing relative comparison. Move existing selected-output/hash charges before QR, SVD, inverse, solve, Cholesky and pseudoinverse kernels without changing work caps or adding dependencies. Add exact analytic rank-one pseudoinverse, rectangular QR, multi-RHS solve, cutoff and extreme-scale norm regressions; existing NumPy golden tests remain. Backend scratch allocations, full factor validation, intermediate overflow, extreme ill-conditioning and benchmark measurements remain review items. Compiler, Rustfmt, Clippy and regression results are pending; no Actions requested.
