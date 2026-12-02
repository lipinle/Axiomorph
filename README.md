<p align="center"><img src="https://raw.githubusercontent.com/lipinle/Axiomorph/c3227fda82352d8d38412ac911148401f3f1c3e3/assets/app-icon/axiomorph.png" width="112" alt="Axiomorph icon"></p>

# Axiomorph

**Scientific spreadsheet and tensor computing.**

Axiomorph combines a familiar spreadsheet interface with a Rust numerical engine. A cell can represent an entire multidimensional tensor rather than just an individual number.

[Try the preview](#try-the-linux-preview) · [Active development](https://github.com/lipinle/Axiomorph/tree/automation/axiomorph-24h) · [Roadmap](ROADMAP.md) · [Documentation](https://github.com/lipinle/Axiomorph/blob/automation/axiomorph-24h/docs/README.md) · [Issues](https://github.com/lipinle/Axiomorph/issues)

> **Development preview — 0.20.0, Linux x86_64 first.** The default `main` branch is an older baseline; this page describes the active development branch, `automation/axiomorph-24h`. No official Alpha or Stable release has been published.

## What Axiomorph offers

| Area | Capability in the development branch |
| --- | --- |
| Spreadsheet | Formulas, charts, tables, statistical and financial calculations, Solver and Goal Seek |
| Tensor cells | Dense finite Float64 tensors, up to 16 dimensions and 8,388,608 elements each |
| Linear algebra | Matrix products, LU solve, QR, SVD, determinant, inverse, numerical rank and condition diagnostics |
| Scientific computation | Explicit and implicit einsum, broadcasting, slicing, elementwise operations and reductions |
| Tensor Explorer | Paged multidimensional values, heatmaps, histogram and row/column profiles |
| Workspaces | Explicit links between up to three participating open workbooks |
| Data formats | Native JSON, NPY/NPZ, and independent numeric snapshots to XLSX/CSV/TSV/HTML |
| Runtime | Local CPU computation, immutable shared buffers, bounded work and reachability-based GC |

The latest source adds Cholesky, pseudoinverse and other functions, bringing the Tensor worksheet library to **49 functions**. All five targeted validation shards for those additions passed ([3ba66c5](https://github.com/lipinle/Axiomorph/actions/runs/46898191522)). The available AppImage is the earlier 30-function preview.

## Try the Linux preview

**[Download the Linux x86_64 preview ZIP](https://github.com/lipinle/Axiomorph/actions/runs/46881209588/artifacts/15603549096)** (53 MB; GitHub sign-in may be required; expires 2026-12-09 12:40 UTC).

Extract the ZIP and run from the extracted directory:

```sh
sha256sum -c SHA256SUMS
chmod +x Axiomorph-0.20.0-linux-x86_64.AppImage
./Axiomorph-0.20.0-linux-x86_64.AppImage
```

If FUSE is unavailable, use `--appimage-extract-and-run`. This is a temporary Actions artifact from commit `b86f962`, not an official release. Linux Mint startup, large tensor creation and summation were tested by the maintainer. Use disposable files while manual acceptance continues.

## Quick example

Enter a diagonal matrix in A1:B2 with diagonal values 3 and 4 and zeros elsewhere. In D1 enter `=TENSOR(A1:B2)`.

| Formula | Expected result |
| --- | --- |
| `=TENSOR.SHAPE(D1)` | 2,2 |
| `=TENSOR.NORM(D1)` | 5 |
| `=TENSOR.DET(D1)` | 12 |
| `=TENSOR.GET(TENSOR.EINSUM("ii",D1))` | 7 |

Save live tensors using native JSON. Export numeric snapshots when you need Excel interoperability; Excel does not evaluate custom TENSOR formulas.

## Development and limitations

Use the [active development branch](https://github.com/lipinle/Axiomorph/tree/automation/axiomorph-24h) to build the current source:

```sh
git clone --branch automation/axiomorph-24h https://github.com/lipinle/Axiomorph.git
cd Axiomorph
cargo build --locked --release -p gridcraft
./target/release/gridcraft
```

The package name `gridcraft` is retained internally. See the [development README](https://github.com/lipinle/Axiomorph/blob/automation/axiomorph-24h/README.md) for Rust/native library requirements, current status and full limits.

The preview is CPU-only and supports finite Float64 tensors. Limits are per tensor and workbook, not a process-wide RAM cap. Eigen decomposition, dedicated numerical calculus, FFT, sparse/complex tensors and ODE solvers remain future work. Windows, macOS and web packages are not qualified Axiomorph release targets.

## License and credits

Axiomorph is an independent modified fork of [GridCraft](https://github.com/storytold/gridcraft), by the ArtCraft Team and GridCraft contributors. Not affiliated with or endorsed by ArtCraft.

The inherited software is available under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Copyright (c) 2026 ArtCraft Team and the GridCraft contributors. See [NOTICE](NOTICE), [attribution](ATTRIBUTION.md) and [contributors](docs/contributors.md). Upstream trademarks are not granted by the software license.
