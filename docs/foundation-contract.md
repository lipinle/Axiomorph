# Foundation contract (provisional)

Axiomorph is a reusable scientific spreadsheet base. During the feature freeze, changes are limited to correctness, stability, performance, security and maintainability. This document records supported design boundaries, not a promise of stable ABI or a published SemVer API.

| Layer | Extension boundary |
| --- | --- |
| core | Immutable finite Float64 TensorBuffer; content-addressed AXT2 keys, checked shapes |
| tensor | Tensor, BinaryOp, UnaryOp, decomposition results, einsum and NPY/NPZ codec APIs; no GUI or filesystem |
| functions | FnSpec registration and Ctx evaluation; charge work before expensive operations; resolve buffers through the host |
| model | Workbook-owned TensorStore and explicit reachability scan; snapshot ownership and exact-bit JSON |
| calc | Formula evaluation and dependency propagation; never publish partially cancelled results |
| engine | Session commands, explicit document links, staged edits and file operations |
| ui-egui | Render bounded previews and invoke engine commands; avoid moving numerical state into the view |

## Invariants

- Axis conventions: Rust zero-based, worksheet one-based; scalar shape is empty and axes otherwise nonzero. Preserve finite-only Float64, C-order and current element/work caps.
- Do not alter AXT2 digest, signed-zero representation, native JSON field layout or existing worksheet names without an explicit migration and round-trip test.
- Keep buffers immutable and shared. A sweep may remove only unreachable keys from the current index, and must not invalidate undo, other snapshots or live links. Unknown executable expressions disable GC; never use a broad function-prefix trust rule. Review the explicit GC allowlist if a downstream fork adds a function.
- Refuse malformed input or resource-limit failure without publishing partial workbook changes. Avoid in-place file destruction; validate round trips and cancellation before acceptance.
- Preserve locked dependency versions and upstream licenses. Existing per-object/workbook budgets are not a global RSS guarantee. CPU-only kernels are the supported preview path.

## Validation gate

Before an integrated stable foundation: focused regression tests for changed layers; consolidated Rustfmt, strict Clippy, native builds, regression and numerical golden tests; parser mutation tests and dependency review; manual Mint workbook save/reopen, undo/redo, import/export and same-process memory stress. Record exact revisions, outcomes and limits. Test evidence from earlier revisions is not a fresh full validation. Keep the main integration checkpoint unchanged while hardening.

## Maintainer and downstream obligations

- The native worksheet registry is frozen at 49 tensor names. The GC allowlist remains explicit, not derived from a prefix or arbitrary registry entry. A downstream addition must review whether it can synthesize opaque references, retain runtime state, or invoke arbitrary code; otherwise keep GC fail-closed. The engine regression checks all currently registered tensor names against actual root scanning.
- AXT2 keys identify finite immutable data within an owning workbook snapshot; copy and transfer require importing payloads before publishing references. Saved, undo/redo, clipboard and staged snapshots may extend lifetimes independently of the current index. Logical bytes and Weak tests do not measure allocator RSS.
- Native background computation is single-flight and cooperative. It may finish a bounded kernel before observing cancellation; results require live document/revision/identity/trust/pin checks before publication. The GC cancellation API returns no partial roots.
- The tensor worksheet registry and legacy AXT1 decoder are native-only. Browser builds may retain validated stored AXT2 snapshots but must reject legacy link envelopes they cannot validate. No browser numerical support is promised.
- Native save refuses symlink/special destinations and checks metadata before publication. The pre-rename check is best effort, not a filesystem transaction lock. New-file export must not overwrite an existing destination. Directory fsync and unsupported filesystem flushes limit power-loss guarantees.
- Keep internal GridCraft crate names, existing serialized schema and upstream licensing/credits until an explicitly reviewed migration. Linux preview is the supported packaging scope; legacy icon derivatives and non-Linux publishing identities remain separate work.

## Consolidated validation handoff

Reviewed source baseline: main `74cc18a70a4c0835f842a17a683b67cc7dd756f0`; pre-round-14 hardening tip `e35cdcfa03bad06da72d321724fdc207df360c45`. The compare inventory has 14 commits (13 hardening rounds plus one branding cleanup), 45 changed paths, zero commits behind main. No manifest or workflow changes in that inventory; Cargo.lock has one version/checksum update. Registry/allowlist source comparison: 49/49 exact, no missing or extra names. NumPy 2.3.5 independently reproduced the 282-byte stored NPZ fixture byte for byte. These are source/fixture checks, not a Rust build or a full source security audit.

**Do not dispatch until the maintainer explicitly authorizes Batch Validation.** The current planner is restricted to the old automation branch. At authorization, review a separate workflow-only change permitting manual dispatch on `hardening/feature-freeze` while retaining the repository guard and existing automation push restrictions. Do not revive automatic development or trigger inherited workflows. Confirm dispatch availability on the default branch; if unavailable, agree a safe route with the maintainer rather than changing main silently.

Use the existing 20 shards once on the reviewed exact revision: build-desktop, build-other, tensor-tests, regression-desktop, regression-ui, regression-engine, regression-calc, regression-xlsx, regression-formulas, regression-core, regression-data, regression-cli-mcp, regression-tools, rustfmt, clippy-desktop, clippy-engine, clippy-core, benchmark-tensor-single, benchmark-tensor-parallel, benchmark-gc. Existing workflow commands use locked Cargo build/test, `cargo fmt --all -- --check` and Clippy `--all-targets -- -D warnings`. Do not weaken lint configuration or tests. Record toolchain and exact SHA; retry only affected shards after fixes and carry forward evidence only for unchanged inputs. Linux matrix alone does not establish wasm or other OS compatibility.

Remaining gates: current full RustSec audit and locked resolution; exact zip 9.8.2 API/build and ZIP64 compatibility; OPC aggregate limits, broad parser fuzzing, long binary formula trees, macro-preserving save peak memory, crash recovery and multi-step history, extreme conditioning/backend scratch memory, runtime spill byte accounting and benchmark evidence. Audit packaging references and regenerate legacy icon derivatives before non-Linux release, preserving attribution. Manual Mint acceptance must include open/save/reopen, malformed inputs, links and consent, clipboard/history, cancellation, same-process reclamation and measured performance. Do not claim stable, publish or merge until the maintainer accepts these gates. No Cargo/Rustfmt executable is available in the current review environment.

Post-audit checkpoint: the original 20 shards passed cumulatively before dependency remediation. The six exact maintenance risks were explicitly accepted, not suppressed. XLSX/XLSB and registry patch validation remains pending. The independent Axiomorph artwork now replaces all legacy icon derivatives at their compatibility paths; non-Linux publishing identity remains outside preview scope. Preserve upstream licenses and historical attribution. No stable merge or release authorized.
