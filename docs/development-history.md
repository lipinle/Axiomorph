# Historical development log

> Archived checkpoint notes. Pending statements below describe their original revisions, not current status. See [current roadmap](../ROADMAP.md).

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

## Scientific scope reduction (development branch)

- Remove Draw, decorative object insertion, WordArt, form-control creation, spelling, Flash Fill, workbook-theme editing, and macro authoring/execution commands from the normal scientific workflow.
- Keep the workbook model, XLSX readers/writers, existing object rendering, charting, equations, statistics, Solver, data validation, and CLI.
- Pending: check legacy shortcuts and context menus, migrate tests that intentionally exercise removed commands, separate desktop identity and upstream launcher/nightly runtime, then verify formatting, lint, build and file round trips. Web and platform-specific packages remain in source for compatibility but are not release priorities.

## Tensor engine implementation (scientific-scope)

- Initial standalone dense f64 engine added under `crates/tensor`: ndarray storage and broadcasting, Rayon parallel elementwise operations, faer-backed general axis contraction and limited explicit einsum.
- Added shape, finite-value and operation-budget checks plus regression tests. Build and test results pending the consolidated validation run.
- Next: review dependency resolution and lockfile, connect tensor handles and names to formula evaluation, add storage/persistence, extend linear algebra and einsum, then integrate the three-file workspace and explorer.

### Phase 2 — Tensor operations

Implemented expanded arithmetic, unary math, shape transforms, strided slicing, joins, reductions and shape preflight. Added seven regression tests. Source implementation complete for the initial nonempty dense f64 API; compilation and numerical verification remain pending manual batch validation.

### Phase 3 — Linear algebra and contraction

Implemented determinant, LU solve/inverse, thin QR/SVD, numerical rank and matrix utilities using faer. Expanded explicit einsum to one to four operands including diagonals and batch labels, retaining the optimized two-input path. Added six tests and operation budgets. Verification pending consolidated validation; eigen decomposition and optimized multi-operand contraction planning remain optional follow-up.

### Phase 4 — Experimental worksheet formulas and named tensors

Registered 25 native TENSOR functions and connected them to existing workbook names, cell references and evaluator work accounting. Added three calculation regression tests. A bounded self-contained AXT1 text transport (1,900 elements) avoids adding a new Value variant before the workbook and export paths are migrated. Native large-tensor values, persistent registry, UI display, save/reopen verification and final lockfile review remain pending. Root workspace now includes tensor; batch workflow resolves dependencies before locked validation. No tests have run.

### Phase 5 — Cross-file tensor snapshots

Added native session commands to enumerate open workbooks, link validated tensor snapshots by workbook UID and cell address, refresh explicitly, inspect link status and disconnect without deleting workbook data. Up to three participating workbooks and 32 links; document-level cycle detection and upstream-staleness propagation. Destination names and cells are regular workbook data. Links themselves are session-only; automatic live recalculation across files, persistent link identity/rebinding, a workspace-wide refresh scheduler and large tensor storage remain deferred. Four engine tests added; validation pending.

### Before Phase 6 — Large tensor storage

Implemented workbook-owned content-addressed Float64 buffers and AXT2 handles, replacing the 1,900-element worksheet bridge limit with the engine's 8,388,608-element cap. Added pool budgets, Arc sharing, exact-bit JSON serialization, cross-workbook payload transfer, export refusal and basic cell summaries. Added four tests; all still pending batch verification. Safe garbage collection, zero-copy engine adapters, clipboard integration and full-size persistence profiling remain follow-up tasks.

### Phase 6 — Tensor Explorer and UI

Implemented a native Tensor ribbon with Explorer, Workspace and Named Tensors. Explorer resolves AXT2 buffers without copying the full tensor, supports row/column axis selection, fixed coordinates, 12×8 pages, heatmap, exact-value tooltips and explicit full-object min/max/mean. Workspace dialog connects open documents by UID and refreshes/disconnects named snapshots with status display. Three UI-helper tests added. Pending batch build, actual rendering/interaction checks, localization/keytips, persistent dimension names and live workspace refresh.

### Phase 7 — Performance groundwork and benchmarks

Shared TensorBuffer between core/workbook/ndarray, cheap shape-only views, cached AXT2 digest, reduced temporary copies in contiguous faer contraction and worksheet conversion. Added three pointer/ordering/digest regression tests and release CPU benchmark harness with optional manual batch benchmark step. No measured improvement claimed. Actual threshold tuning, global pool reclamation, cancellation, workload-level memory profiling and build verification remain open.

### Phase 8 — Consolidated validation

Prepared the Linux validation batch for the scientific-scope branch: dependency resolution, standalone tensor regression tests, native workspace build, workspace regression tests, and release-mode CPU/memory benchmarks. Rustfmt and Clippy are now mandatory in every batch; the explicit validation marker requests one run without opening a pull request. Results and lockfile review remain pending. No successful build or benchmark is claimed.

**Maintainer validation rule:** Every Batch Validation includes Build, regression tests, Rustfmt (`cargo fmt --all -- --check`) and strict Clippy (`cargo clippy --locked --all-targets -- -D warnings`). Run them together, not on each development commit. Fix findings in consolidated batches. On scientific-scope, the explicit validation marker also requests CPU benchmarks and supersedes an older run on that branch if one is still active.

### Phase 12 — Persistent cross-file tensor links and automatic refresh

Native JSON stores bounded source/target coordinates, saved source path (when available), defined-name identity and the last tensor snapshot. Old JSON remains readable. Non-native exports refuse to discard persistent links. Reopening never opens a source file or restores permission to auto refresh: explicitly select an already-open source and reconnect, then enable automatic refresh. Replacing a saved path requires explicit consent. Up to three bound workbooks and 32 links; disconnected or stale upstream inputs block downstream publication. The native host schedules one ready edge at a time using the existing bounded CPU background worker and checks source/destination identity, revisions, tensor indexes, binding, upstream status and cancellation before publication. Failed or cancelled automatic refresh pauses that link; manual refresh remains available and synchronous. Saved paths are document metadata and may disclose local filenames. GUI testing on Linux Mint and consolidated build/lint/regression verification are pending. Phase 11 retains its documented synchronous paste/structural/CLI paths.

Automatic refresh runs only in the native desktop host when the editor and dialogs are closed. It uses fixed sheet names/cell addresses (not file-system watchers or structural-reference tracking). CLI/API manual commands remain synchronous. Undo restores the prior persisted record and value; reconnect before automatically refreshing an undone link. The source path is an identity hint, not a cryptographic file identity; reconnection always requires an explicit choice of an open source.


### Consolidated validation policy (maintainer, 2026-12-02)

The remaining phases are implemented ahead on automation/axiomorph-24h. Do not start a main batch between phases. Start one consolidated main batch only after all remaining implementation, test additions, review and packaging preparation are complete. Keep the existing validation matrix and standards; collect all failures before making a consolidated correction and retry only affected shards. An unvalidated implementation is not an accepted phase.

Current checkpoint: Phase 13 UI navigation/precision implemented; previous CI run 46849279131 had one UI keytip failure (background recalc vs synchronous embedding), addressed in source but not yet revalidated. Phase 14 core NPY/NPZ codecs with bounds and tests; desktop import/export integration remains. Phase 15 bounded visible-row plot; broader visualization remains. Phase 16 implicit einsum output; advanced algorithms/ellipsis remain to be assessed. Phase 17 settings, tokens, window IDs and profile separation started; remaining upstream assets, metadata, service and launcher audit required. Phase 19 independent AppImage preparation script added; actual build, smoke tests and release readiness not verified. Phase 18 security/performance review and final batch remain pending. Do not publish or merge. All new source changes are unvalidated.

Phase 14 follow-up: native Tensor Explorer offers explicit file-path NPY/NPZ import and single-cell export. NPZ import uses contiguous rows and an adjacent entry-name column; the transaction preflights all destinations, refuses protected/occupied cells, and uses the existing undo path. Exports create new files only. File reads are bounded to 66 MiB. Added a transaction/round-trip/overwrite regression case. No new CI has run; native file dialogs, multi-tensor NPZ export, complete security/performance review and packaging verification are pending.

Phase 14 review: validate raw ZIP entry names and actual bounded central-directory records before opening NPZ; reject duplicate case-insensitive names, split/ZIP64 central directories and excess entries; enforce remaining tensor allocation budget before decoding values. Multi-row NPZ export supports 1–32 consecutive tensor cells with names from their adjacent column. Added regression cases. Native file picker, broader visualization, remaining identity checks and packaging validation remain open. No main batch triggered.

External review follow-up: remove global-scale pivot threshold, expose SVD reciprocal condition diagnostics (Rust and worksheet), inherit workspace lints, make ndarray view fallible, share pinned numerical dependencies, reduce explicit contraction copies and document scientific limits. Added regression cases; no compile or numerical benchmark claim. Remaining review: golden/fuzz fixtures, numeric snapshot export, identity coverage, AppImage and memory measurements, upstream dependency mirror. Main validation remains deferred.

External review follow-up 2: independent numeric snapshot exports (XLSX/CSV/TSV/HTML), simplified direct contraction matrix construction, current tensor specification, NumPy-generated golden inputs/results and deterministic parser mutation corpus, and targeted native menu/Windows metadata branding. Remaining: real CI, peak RSS and cancellation measurements, full identity/packaging audit, dependency mirror (lipinle/craft-libs was not available at review time). No release claim and no validation marker.

Repeated review: correct TSV separator and add a TSV regression; worksheet factorization calls charge estimated work before execution. Existing large-file error compatibility retained. No CI triggered. Native toolchain not available in this session; final compile, Rustfmt, strict Clippy, golden tests, benchmarks and real Mint AppImage verification remain outstanding.

Runtime/packaging review: separate web preference keys, command API and host event prefix; extend nightly profile fences to Axiomorph install locations while retaining GridCraft fences; guard all updater execution paths with the disabled fork update policy. Add native NumPy file pickers and numeric snapshot save picker. Independent AppImage script checks exact stable build version, absolute paths and runs an extracted launcher smoke test before publishing its local output. Legacy release pipelines remain unsupported for the fork; do not invoke them. The 20-shard native matrix is unchanged; web and real AppImage smoke tests remain unverified. No main batch triggered.

Phase 15–16 follow-up: scientific preview includes bounded row/column profiles and a 12-bin visible-page histogram, with extreme-value normalization and regression coverage. Existing thin QR/SVD, numerical rank and Frobenius norm are available to worksheet formulas; singular-value diagnostics avoid materializing unused U/V TensorBuffers. Worksheet tests cover new functions and implicit einsum. Eigen decomposition and ellipsis are explicitly deferred in the finite Float64 preview scope. No main batch triggered; compile/Clippy/rustfmt and runtime UI remain unverified.

Phase 17–18 review: isolated framework host/app ID and replaced the displayed desktop/framework raster icon with Axiomorph artwork; retained inherited source files and license notices. Unix file opens use nonblocking/no-controlling-terminal flags and descriptor validation, closing the known FIFO swap race. Tensor import refuses data validation cells and occupied persistent link destinations. NPZ raw directory records reject encrypted, unsupported-codec, duplicate and unsafe names before indexing. Added large-output and permuted-axis benchmark workloads with numerical checks. These are source changes, not measured results. Native AppImage, full formatting/build/lints, real RSS and regression acceptance remain pending. No main batch triggered.

Pre-validation review: corrected the five NumPy NPY hex fixtures against actual NumPy 2.3.5 output (160/144-byte objects), added exact header checks, verified PNG generation/decoding, removed an unnecessary general-einsum copy fallback, added NPZ encrypted-directory regression, and restricted UI file actions by extension. Desktop build shard now includes a headless binary identity and shell syntax check without adding jobs. AppImage packaging refuses existing output before compiling. Rustfmt, Clippy, native build and real AppImage packaging still require an actual Rust/Linux toolchain. No batch triggered on this commit.

Final candidate checkpoint (2026-12-02): Phase 13–17 implementation is ready for acceptance testing within the documented finite-CPU preview scope. Phase 18 final validation is requested by this commit, with all 20 existing shards selected exactly once. No passing result is asserted before the jobs complete. The desktop build shard now produces an optimized Linux x86_64 AppImage with pinned appimagetool/runtime hashes, checks the extracted launcher's version and retains an Actions artifact only (no release or tag). The benchmark shards time their compiled executables instead of counting compiler RSS. The new NPZ decoder uses exact-size reserved entry storage and checks EOF. Remaining limitations: no verified Mint GUI launch, no complete global process memory cap, synchronous file import/export, deferred eigen/ellipsis, inherited git dependency mirror not available; source formatting and strict lint results require CI. Do not merge or publish; collect failures and retry affected shards only.

Final validation result: run 46869634393 at 18db8e3 completed 15/20 shards successfully. Both builds (including the optimized Linux AppImage, artifact 15599860394), all nine regression shards and all three benchmarks passed. Tensor suite: 35/36 tests passed, including all NumPy golden tests; the remaining assertion incorrectly expected implicit output to fail. All three strict Clippy shards stopped at the same chunks_exact_to_as_chunks lint. Rustfmt reported ten formatting diffs. This corrective commit applies the reported formatting changes, the checked-size byte decoding idiom, and a positive implicit-einsum regression (with an unsupported ellipsis assertion). The retry selects only the five failed shards; prior successes are evidence for the earlier candidate, not new executions. No release publication or merge.

## Linux preview acceptance checkpoint — 2026-12-02

All 20 validation shards have successful results cumulatively across four revisions: initial batch [46869634393](https://github.com/lipinle/Axiomorph/actions/runs/46869634393) (15/20), targeted retry [46873987316](https://github.com/lipinle/Axiomorph/actions/runs/46873987316) (Rustfmt and tensor tests), [46876688085](https://github.com/lipinle/Axiomorph/actions/runs/46876688085) (Clippy engine and core), and [46878181580](https://github.com/lipinle/Axiomorph/actions/runs/46878181580) (Clippy desktop). The last checked source revision is 4877433a1015752d94d56b9fc8a9ff685216625c. These are cumulative results, not a fresh full matrix on one revision. This documentation-only commit requests the desktop packaging shard to build the corrected source, verify the extracted launcher, and retain the AppImage and SHA256SUMS as a temporary Actions artifact. No tag, merge, or public release. Phase 19 acceptance still requires an actual Linux Mint GUI smoke test and user approval.

### Linux Mint smoke test

Download the new workflow artifact, extract the ZIP in a user-owned directory, and run from that directory:

```bash
sha256sum -c SHA256SUMS
chmod +x Axiomorph-0.20.0-linux-x86_64.AppImage
./Axiomorph-0.20.0-linux-x86_64.AppImage --version
./Axiomorph-0.20.0-linux-x86_64.AppImage
````

Use a disposable workbook, not production data. Check startup, cell editing, save/reopen, tensor formulas and Explorer, NPY/NPZ interchange, numeric snapshot, undo/redo, cancellation and memory behavior. If FUSE is unavailable, try `--appimage-extract-and-run`. Record errors and OS/library compatibility. Headless version checks do not establish GUI compatibility.

Post-preview numerical extension: add 19 worksheet functions (11 unary transformations, two extrema reductions, four existing matrix/shape helpers, Cholesky and truncated-SVD pseudoinverse). Keep dependency and workbook format unchanged. Strict symmetry required for Cholesky; no silent regularization. PINV requires an explicit relative tolerance. Add reconstruction/domain and worksheet regression tests. Targeted validation only; the previous AppImage is unchanged and does not contain these additions.
