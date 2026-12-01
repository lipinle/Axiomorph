# Axiomorph

**Scientific spreadsheet and tensor computing**

Axiomorph is an independent Rust-based fork of GridCraft, focused on numerical mathematics, multidimensional arrays and coordinated calculations across multiple files.

> **Development status:** early fork. An independent tensor core is in development on scientific-scope; full-size native tensor cells, a linked three-file workspace and fork-specific installers are not yet implemented or verified. No official Axiomorph binaries are available.

## Direction

- Retain the existing spreadsheet, formula, workbook and file-format engines.
- Prioritize numerical mathematics, linear algebra and tensor operations.
- Develop a focused workspace for three cooperating calculation files.
- Simplify office-oriented interface features without breaking workbook compatibility.
- Optimize measured CPU and memory bottlenecks rather than rewriting the engine.

See [ROADMAP.md](ROADMAP.md) for milestones.

## Development

The inherited workspace uses Rust 1.95 or later (see [Cargo.toml](Cargo.toml)). Linux is the first target. The internal Cargo package names are temporarily retained to avoid breaking dependencies during the initial rebrand.

```sh
git clone https://github.com/lipinle/Axiomorph.git
cd Axiomorph
cargo build --locked -p gridcraft
cargo test --locked --workspace
```

These are inherited source-build commands, not a verified release or installation procedure. Do not install or redistribute inherited packages until the application identity, user-data isolation, artwork and release configuration have been reviewed.

## License and attribution

Axiomorph is based on [GridCraft](https://github.com/storytold/gridcraft) by the ArtCraft Team and GridCraft contributors. It is independently maintained and is not affiliated with, endorsed by or supported by the ArtCraft Team.

The inherited code is available under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Copyright (c) 2026 ArtCraft Team and the GridCraft contributors. See [NOTICE](NOTICE), [ATTRIBUTION.md](ATTRIBUTION.md) and [contributors](docs/contributors.md) for upstream and third-party credits.

ArtCraft trademarks and logos are not licensed under the software license. The original restricted logo files have been removed from the current source tree. The upstream brand terms are retained as a reference, not as a grant of permission. Open-source dependency and asset names remain where needed for accurate attribution and compatibility.

[Issues](https://github.com/lipinle/Axiomorph/issues)

## Scientific scope (development)

The scientific-scope branch removes office-oriented ribbon tools and their registered commands while retaining document-model and file-format compatibility code. Existing objects and scripts are not deliberately erased from imported workbooks. Compatibility round trips and builds still require verification; this is not a release.

## Tensor engine (experimental)

See [crates/tensor](crates/tensor/README.md) for the ndarray + faer + Rayon backend and its current limitations. The native worksheet formula bridge is experimental and currently uses a bounded text payload; the GUI explorer is not yet connected. Compilation and tests are pending batch validation.

Phase 2 extends the standalone tensor API with unary math, strided indexing, joins and axis reductions. See the tensor README for supported operations and limitations.

Phase 3 adds faer-based matrix decompositions and solves, plus explicit multi-input and batched einsum. Verification remains pending.

Phase 4 adds 25 `TENSOR.*`/`TENSOR` worksheet functions and named references through the existing Name Manager. Small tensor values use a provisional exact-bit text transport, not native large-object storage. See the tensor README for limits and examples. Root lockfile resolution and regression testing are pending.

Phase 5 introduces explicit three-workbook tensor snapshot links, cycle checks and staleness inspection. Links are manual-refresh and session-only; persisted values are snapshots, not live external formulas. No automatic file access. See the tensor README for command details and current limits.

Native large-tensor storage replaces new AXT1 results with workbook-owned Float64 payloads and short AXT2 handles. The source implementation targets 8,388,608 elements per object and a 256 MiB raw-data pool per workbook snapshot. Native JSON persistence and explicit cross-file transfer are included; validation and safe reclamation are pending.

Phase 6 adds a native Tensor ribbon, paginated read-only multidimensional explorer, visible-page heatmap, on-demand full tensor statistics, and a cross-workbook snapshot manager. Named tensors reuse Name Manager. GUI/build verification is pending.

Phase 7 shares immutable Float64 buffers across workbook and ndarray, adds zero-copy shape-only transforms, caches tensor digests and avoids redundant contiguous contraction copies. A manual release CPU benchmark suite is included; performance has not yet been measured.
