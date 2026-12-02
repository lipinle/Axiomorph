<p align="center"><img src="assets/app-icon/axiomorph.png" width="112" alt="Axiomorph icon"></p>

# Axiomorph

**A scientific spreadsheet for numerical mathematics and multidimensional data.**

Axiomorph combines a familiar spreadsheet interface with an immutable CPU tensor engine written in Rust. A cell can hold a complete Float64 tensor, rather than forcing every element into a separate spreadsheet cell. Based on GridCraft, independently maintained.

[Get the preview](#try-the-linux-preview) · [Features](#features) · [Examples](#quick-examples) · [Roadmap](ROADMAP.md) · [Documentation](docs/README.md) · [Issues](https://github.com/lipinle/Axiomorph/issues)

> **Status: 0.20.0 development preview, Linux x86_64 first.** The earlier candidate passed all 20 validation shards cumulatively. The 19 additional tensor functions passed their five targeted checks on [3ba66c5](https://github.com/lipinle/Axiomorph/actions/runs/46898191522). The available AppImage predates those additions. No official Alpha or Stable release has been published. The reviewed development source is now synchronized with `main`; further work continues on the development branch.

## Project direction

Feature freeze: the existing scientific spreadsheet is the foundation for downstream forks. Future core work prioritizes correctness, reliability, performance, security and documented extension boundaries rather than new mathematical features.

## Features

| Area | What you can do |
| --- | --- |
| Spreadsheet | Worksheets, ordinary formulas, tables, charts, statistics, financial functions, Solver and Goal Seek |
| Tensor cells | Dense finite Float64 data, up to rank 16 and 8,388,608 elements per tensor |
| Numerical mathematics | Matrix products, LU solve, QR, SVD, determinant, inverse, rank, condition diagnostics, explicit/implicit einsum |
| New validated source | Cholesky, pseudoinverse, identity, diagonal, trace, extrema, flattening and unary functions; 49 tensor worksheet functions in total |
| Explorer | Paged slices, heatmaps, histograms, row/column profiles and explicit full-data statistics |
| Workspaces | Explicit tensor links between up to three participating open workbooks |
| Interchange | NPY/NPZ import/export, native JSON persistence, numeric snapshots to XLSX/CSV/TSV/HTML |
| Engine | Rust, ndarray, faer and Rayon; immutable shared buffers and bounded CPU work |

## Try the Linux preview

[Download the tested Linux x86_64 preview ZIP](https://github.com/lipinle/Axiomorph/actions/runs/46881209588/artifacts/15603549096) (53 MB; GitHub sign-in may be needed; expires 2026-12-09 12:40 UTC). It contains the AppImage and `SHA256SUMS`. This package is from commit `b86f962`, with 30 tensor worksheet functions.

Extract the ZIP, open a terminal in its directory, and run:

```sh
sha256sum -c SHA256SUMS
chmod +x Axiomorph-0.20.0-linux-x86_64.AppImage
./Axiomorph-0.20.0-linux-x86_64.AppImage
```

If FUSE is unavailable, try the AppImage with `--appimage-extract-and-run`. Use disposable workbooks. The maintainer has successfully launched this preview on Linux Mint and tested tensor creation and summation. GUI acceptance, native JSON save/reopen, interchange and long-running memory behavior still require broader testing. No automatic installer or cross-platform compatibility guarantee.

## Quick examples

Enter 3, 0, 0, 4 in A1:B2 as a diagonal matrix. Put `=TENSOR(A1:B2)` in D1.

| Formula | Expected result |
| --- | --- |
| `=TENSOR.SHAPE(D1)` | 2,2 |
| `=TENSOR.NORM(D1)` | 5 |
| `=TENSOR.DET(D1)` | 12 |
| `=TENSOR.GET(TENSOR.SVD(D1,"S"),1)` | 4 |
| `=TENSOR.RCOND(D1)` | 0.75 |
| `=TENSOR.GET(TENSOR.EINSUM("ii",D1))` | 7 |

Select a tensor cell and open Tensor Explorer to inspect its values. AXT2 is an internal workbook-local reference, not an ordinary number. Save a workbook with live tensors as native JSON. For Excel, export independent numeric values or convert a bounded slice to ordinary cells; Excel does not implement custom TENSOR functions.

## Limits and safety

- CPU only; finite Float64, nonempty axes, no complex tensors.
- At most 64 MiB of raw data per tensor, 256 MiB of logical payload and 256 objects per workbook pool. Undo history, other workbooks and temporary allocations have separate lifetimes; these are not global RAM caps.
- Bounded computation and input validation; no guarantee of accuracy for ill-conditioned matrices.
- NPY/NPZ interchange is restricted to supported finite Float64 arrays; no arbitrary Python execution by the codec.
- Eigen decomposition, dedicated calculus, FFT, sparse tensors and ODE solvers remain future work.
- Linux preview only. Inherited platform packaging, upstream release pipelines and external updater feeds are not supported Axiomorph release paths.

## Build from source

Build the current main-branch source (use `automation/axiomorph-24h` for ongoing development):

```sh
git clone https://github.com/lipinle/Axiomorph.git
cd Axiomorph
cargo build --locked --release -p gridcraft
./target/release/gridcraft --version
./target/release/gridcraft
```

Rust 1.95+ is declared by the workspace; the recent CI used Rust 1.100.0. Native Linux development libraries are listed in [Batch Validation](.github/workflows/axiomorph-batch.yml). Internal package names remain `gridcraft` for compatibility. See [release and package instructions](docs/releasing.md) and [tensor API](crates/tensor/README.md).

## License and credits

Axiomorph is an independent modified fork of [GridCraft](https://github.com/storytold/gridcraft), by the ArtCraft Team and GridCraft contributors. Not affiliated with or endorsed by ArtCraft.

The inherited software is available under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Copyright (c) 2026 ArtCraft Team and the GridCraft contributors. See [NOTICE](NOTICE), [attribution](ATTRIBUTION.md) and [contributors](docs/contributors.md). Upstream trademarks are not granted by the software license.
