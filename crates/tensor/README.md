# Axiomorph Tensor Engine

Independent dense f64 CPU backend using ndarray 0.17.2, faer 0.24.4 and Rayon 1.12.0.

- Scalar through rank-16 tensors; immutable shared ownership.
- Checked dimensions, indexing, reshape, axis permutation, nonempty slicing, broadcasting and reductions.
- Parallel elementwise arithmetic above 32,768 elements; faer matrix multiplication for general axis contraction.
- Explicit two-input einsum subset; no diagonal, ellipsis, or retained shared batch axes yet.
- Non-finite input/output rejected; max 8,388,608 elements per tensor, 1 billion estimated multiply-accumulates per contraction. These are per-operation bounds, not global RAM guarantees.
- Copying transforms materialize results in logical row-major order. No zero-copy reshape guarantee.
- Temporary independent Cargo workspace to preserve the existing root Cargo.lock. Resolve and review its lockfile during batch validation, then integrate with the root workspace and workbook/formula engine.

```sh
cargo test --manifest-path crates/tensor/Cargo.toml
```

Not yet compiled or benchmarked. Formula integration, registry persistence, NPY I/O, full einsum, advanced decompositions, cancellation, workspace links and GUI remain future work.

## Phase 2 additions

Unary math, power/min/max arithmetic, strided slices, axis selection, flatten/transpose, squeeze/expand, concatenate/stack, gather, axis reductions and borrowed read-only views. Invalid domains and oversized outputs return errors. Empty tensors, negative strides, zero-copy shape transformations and cancellation are not supported yet. Seven additional regression tests are included; none have run yet.
