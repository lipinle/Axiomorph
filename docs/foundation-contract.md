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
