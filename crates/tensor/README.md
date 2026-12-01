# Axiomorph Tensor Engine

Independent dense f64 CPU backend using ndarray 0.17.2, faer 0.24.4 and Rayon 1.12.0.

- Scalar through rank-16 tensors; immutable shared ownership.
- Checked dimensions, indexing, reshape, axis permutation, nonempty slicing, broadcasting and reductions.
- Parallel elementwise arithmetic above 32,768 elements; faer matrix multiplication for general axis contraction.
- Explicit one-to-four-input einsum; diagonal, reductions and retained batch axes supported. No ellipsis or implicit output.
- Non-finite input/output rejected; max 8,388,608 elements per tensor, 1 billion estimated multiply-accumulates per contraction. These are per-operation bounds, not global RAM guarantees.
- Copying transforms materialize results in logical row-major order. No zero-copy reshape guarantee.
- Integrated into the root Cargo workspace in Phase 4. The checked-in root Cargo.lock is still pending dependency resolution and review; the batch workflow resolves it before locked builds.

```sh
cargo test -p axiomorph-tensor
```

Not yet compiled or benchmarked. Native large-tensor cell storage, registry persistence, NPY I/O, ellipsis/implicit einsum, advanced decompositions beyond QR/SVD, cancellation, workspace links and GUI remain future work.

## Phase 2 additions

Unary math, power/min/max arithmetic, strided slices, axis selection, flatten/transpose, squeeze/expand, concatenate/stack, gather, axis reductions and borrowed read-only views. Invalid domains and oversized outputs return errors. Empty tensors, negative strides, zero-copy shape transformations and cancellation are not supported yet. Seven additional regression tests are included; none have run yet.

## Phase 3 additions

Faer-backed determinant, LU solve/inverse, thin QR and thin SVD; numerical rank, trace, diagonal and stable norm. General explicit einsum supports one to four operands, repeated labels and batched contractions, with the original faer fast path for simple contractions. Generic path and factorization work have conservative preflight budgets. Pivot checks are heuristic; eigenvalues, sparse/batched decompositions, full NumPy broadcasting semantics and contraction path optimization remain deferred. Six additional regression tests are included. No build or numerical verification has run yet.

## Phase 4: initial worksheet integration (historical)

Native builds register 25 TENSOR functions in the existing formula library. A temporary AXT1 text envelope holds exact f64 bits and shape in a single cell, so ordinary cell references, LET and defined names use the existing dependency graph without global mutable handles. The worksheet bridge is capped at 1,900 elements per tensor (the independent Rust API retains its 8,388,608-element limit). Index/axis arguments are one-based; slice endpoints are inclusive. Use TENSOR.ARRAY for rank <= 2 or TENSOR.VALUES to flatten. Native tensor values, large objects, direct arithmetic operators, pretty cell rendering and cross-file links are not implemented. XLSX interoperability, save/reopen and formula recalculation tests must be verified before distribution; Excel cannot evaluate the custom functions. The lockfile is not yet regenerated. 

Example:

- B1: `=TENSOR(A1:A4,"2,2")`
- Name Manager: `InputTensor` refers to `=Sheet1!$B$1`
- C1: `=TENSOR.GET(InputTensor,2,1)`
- D1: `=TENSOR.ARRAY(TENSOR.MATMUL(InputTensor,InputTensor))`

AXT1 was provisional and has been superseded for new results by the AXT2 storage implementation below.

## Phase 5: cross-workbook snapshot references

Native engine commands: `workspace.tensorDocuments`, `workspace.tensorLinks`, `workspace.tensorLink`, `workspace.tensorRefresh`, `workspace.tensorUnlink`. Open all workbooks explicitly before linking; `sourceDoc` is the session UID, `sourceSheet` and `sourceCell` identify an existing tensor envelope. In the active destination choose a blank ordinary `targetCell`, `targetSheet`, and unique workbook `name`. The destination receives a normal named-cell snapshot. Refresh upstream first, then downstream; inspect status before relying on a result. Links are session-scoped and address-based, do not follow source structural edits automatically, and never open paths. On close/reopen, reconnect explicitly; existing snapshots remain and are not live. Undo/edit of a destination invalidates its link, preventing overwrite. The original Phase 5 implementation used the 1,900-element bridge; the large-storage update below transfers full AXT2 payloads. Tests pending.

## Native large-tensor storage (before Phase 6)

New worksheet results use short content-addressed AXT2 handles and a workbook-owned immutable Float64 pool, rather than the AXT1 text envelope. Per-object limit: 8,388,608 elements (64 MiB), rank 16. Pool limit: 33,554,432 elements (256 MiB) and 256 distinct objects per workbook snapshot. Same-content objects deduplicate; cloned workbooks and explicit cross-file snapshot links share buffers by Arc. JSON serializes exact IEEE-754 bits and checks content hashes and budgets on load. Save to JSON; engine workbook export to XLSX/CSV/TSV/HTML is refused when a native pool is present. Old AXT1 inputs remain readable.

Limits: the bridge still copies buffers into ndarray for operations; array spills have separate grid and size limits; operation budgets are independent of storage capacity. Pools are append-only and may retain intermediate/obsolete objects until a later safe reclamation implementation; history, concurrent workbooks, temporary computation buffers and JSON encoding can exceed one pool's raw-memory limit. Generic clipboard across workbooks is not a supported transfer mechanism; use workspace tensor links. No build, save/reopen or performance verification yet.

## Phase 6: desktop explorer

Tensor ribbon → Tensor Explorer inspects the selected native tensor cell. Choose worksheet/cell, row and column axes, one-based fixed indices, and row/column pages. Only 96 entries are rendered per page; the explorer borrows the immutable buffer. Heatmap scales to the visible page; full min/max/mean are computed only on request. Tensor Workspace connects explicitly opened workbooks, lists link status, and refreshes or disconnects snapshots. Named Tensors opens the existing Name Manager. Labels are English initially, axes use numeric labels, and the explorer is read-only. No actual GUI run or batch validation has been performed.

## Phase 7: shared CPU storage and benchmarks

Tensor now wraps the workbook's validated immutable TensorBuffer. ndarray borrows a row-major view, and reshape/flatten/squeeze/expand share the same allocation. Formula inputs and outputs transfer Arc handles rather than copying complete Float64 payloads. AXT2 digest bytes are unchanged and cached per immutable buffer; faer inputs avoid redundant flatten copies when axis order is contiguous. Noncontiguous transforms and numeric results still materialize, and faer still constructs its own matrices.

Run `RAYON_NUM_THREADS=1 cargo bench -p axiomorph-tensor --bench cpu` and repeat with the target CPU's worker count (e.g. 4 and 8). CSV-style timing output covers adapter, reshape, broadcast, unary, reduction, hashing, matmul and batched einsum. The manual batch workflow has an optional benchmarks input; /usr/bin/time -v reports peak RSS of the cargo command and children, not isolated tensor allocation. The threshold (32,768 elements) remains provisional until measured. No benchmark, build, speedup or memory measurement has been verified. Global memory reclamation, background cancellation and more efficient general einsum planning remain pending.
