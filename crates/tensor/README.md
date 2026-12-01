# Axiomorph Tensor Engine

Independent dense f64 CPU backend using ndarray 0.17.2, faer 0.24.4 and Rayon 1.12.0.

- Scalar through rank-16 tensors; immutable shared ownership.
- Checked dimensions, indexing, reshape, axis permutation, nonempty slicing, broadcasting and reductions.
- Parallel elementwise arithmetic above 32,768 elements; faer matrix multiplication for general axis contraction.
- Explicit one-to-four-input einsum; diagonal, reductions and retained batch axes supported. No ellipsis or implicit output.
- Non-finite input/output rejected; max 8,388,608 elements per tensor, 1 billion estimated multiply-accumulates per contraction. These are per-operation bounds, not global RAM guarantees.
- Copying transforms materialize results in logical row-major order. No zero-copy reshape guarantee.
- Temporary independent Cargo workspace to preserve the existing root Cargo.lock. Resolve and review its lockfile during batch validation, then integrate with the root workspace and workbook/formula engine.

```sh
cargo test --manifest-path crates/tensor/Cargo.toml
```

Not yet compiled or benchmarked. Formula integration, registry persistence, NPY I/O, ellipsis/implicit einsum, advanced decompositions beyond QR/SVD, cancellation, workspace links and GUI remain future work.

## Phase 2 additions

Unary math, power/min/max arithmetic, strided slices, axis selection, flatten/transpose, squeeze/expand, concatenate/stack, gather, axis reductions and borrowed read-only views. Invalid domains and oversized outputs return errors. Empty tensors, negative strides, zero-copy shape transformations and cancellation are not supported yet. Seven additional regression tests are included; none have run yet.

## Phase 3 additions

Faer-backed determinant, LU solve/inverse, thin QR and thin SVD; numerical rank, trace, diagonal and stable norm. General explicit einsum supports one to four operands, repeated labels and batched contractions, with the original faer fast path for simple contractions. Generic path and factorization work have conservative preflight budgets. Pivot checks are heuristic; eigenvalues, sparse/batched decompositions, full NumPy broadcasting semantics and contraction path optimization remain deferred. Six additional regression tests are included. No build or numerical verification has run yet.
