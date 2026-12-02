# Axiomorph Tensor Engine

A native CPU scientific array engine backed by ndarray, faer and Rayon, with an immutable shared Float64 buffer. Current development specification; see the root roadmap for separate source-validation and packaged-preview checkpoints.

## Representation and limits

- Scalar (rank zero) through rank 16, nonzero axis lengths, logical C-order.
- Finite IEEE-754 binary64 values only; NaN/Inf, complex, integer/structured/object arrays and zero-length axes are not supported.
- At most 8,388,608 elements (64 MiB payload) per tensor. Workbook tensor pool: at most 256 objects and 33,554,432 elements of logical payload; undo and other workbooks have separate lifetimes.
- AXT2 workbook-local content-addressed handles with exact f64-bit JSON persistence, including signed zero. Reshape shares the immutable allocation; other transforms may materialize a new buffer.
- Rust axis indices are zero-based, worksheet indices one-based. Rust slices are half-open; worksheet slice end is inclusive.

## Numerical operations

Construction, checked shape/index operations, reshape, slicing, permutation, broadcasting, concatenate/stack/gather, elementwise operations and reductions. General contraction and matrix multiply use faer. Einsum supports one to four operands, explicit or implicit ASCII output, repeated labels, reductions and retained shared axes. No ellipsis or unequal-label broadcasting. Matrix methods include LU solve/inverse/determinant, QR, thin SVD, trace, norm and numerical rank. Eigen decomposition is not yet supported. Worksheet functions include TENSOR.QR(matrix, "Q" or "R"), TENSOR.SVD(matrix, "U", "S" or "V"), TENSOR.MATRIXRANK(matrix, rtol), TENSOR.NORM(tensor) and TENSOR.RCOND(matrix). Each decomposition is charged against the worksheet evaluation budget.

Computed zero LU pivots are rejected; finite solutions are not guaranteed to be accurate for ill-conditioned inputs. Inspect reciprocal spectral condition number using `reciprocal_condition_2()` or `TENSOR.RCOND(matrix)`. Near zero indicates numerical sensitivity.

Per-operation limits include 1 billion estimated scalar multiply-accumulates for contraction, 20 million general einsum work units and 100 million factorization work units. Contractions additionally cap estimated explicit temporary payloads at 192 MiB. These are not global process RSS guarantees. Worksheet work budgets can refuse a request earlier.

## Scientific preview

Tensor Explorer renders only the selected 12 × 8 slice page. Heatmap, row/column profiles and a 12-bin histogram use visible data only; no full-tensor render or copy is required. Full statistics remain an explicit action.

## Worksheet and files

Native JSON preserves tensors, formulas and links. Excel cannot evaluate custom TENSOR formulas; non-native workbook save refuses to discard live tensors. Tensor Explorer provides NPY/NPZ interchange and independent values-only exports to XLSX/CSV/TSV/HTML (rank 0–2, at most 100,000 cells). These numeric snapshots contain no custom formulas and do not replace the source workbook. Excel or text conversions need not preserve every Float64 bit.

NPY supports C-order finite little/big-endian f64, versions 1–3, bounded ASCII headers; writer emits little-endian v1. NPZ accepts 1–32 named NPY entries with a cumulative tensor element budget. Split archives, ZIP64 central directories, invalid names and duplicate case-insensitive names are rejected. Small ZIP64 local headers are supported by the ZIP reader. No Python code is evaluated and no archive paths are extracted. File exports never overwrite existing destinations.

Use native JSON or NPY for exact persistence; use `TENSOR.ARRAY` and `TENSOR.VALUES` for worksheet numeric conversion, subject to spreadsheet bounds. Cross-workbook links refer only to explicitly open and authorized workbooks; reopen requires reconnection.

## Verification

```sh
cargo test --locked -p axiomorph-tensor
cargo bench --locked -p axiomorph-tensor --bench cpu
```

See root ROADMAP.md for actual CI checkpoint and docs/decisions.md for deliberate limitations. NumPy golden fixtures and parser mutation tests passed in the initial preview validation; all five targeted checks for the 19-function follow-up passed in Actions run 46898191522. Do not interpret a source commit as a passing test or benchmark.

### Follow-up numerical functions (development candidate)

Worksheet additions: TENSOR.ABS, SQUARE, EXP, LN, SIN, COS, TAN, NEGATE, FLOOR, CEIL, ROUND; MIN/MAX with optional one-based axis; IDENTITY, DIAGONAL, TRACE and FLATTEN; CHOLESKY (lower factor, exactly symmetric positive-definite real matrices only); PINV(matrix, rtol) (truncated thin SVD, explicit relative cutoff in [0,1]). All use the existing finite Float64 CPU engine and workbook limits. Pseudoinverse reconstruction is bounded by the factorization work limit and charged separately at worksheet level. No additional dependency. Eigen, general calculus, sparse and complex tensors remain deferred. These additions passed targeted validation (Actions run 46898191522). They are not present in the earlier b86f962 AppImage.

## Foundation maintenance

Feature freeze: additions are now deferred to downstream forks. Preserve the documented finite Float64 and shape semantics. See [foundation contract](../../docs/foundation-contract.md) for extension boundaries and the root roadmap for pending validation.

During hardening, scalar/axis SUM, TRACE and general einsum reductions use compensated logical-order accumulation. MEAN tries the unscaled compensated sum first (preserving subnormal terms), with a magnitude-normalized fallback on overflow. These are not correctly rounded arbitrary-precision operations: intermediate overflow can still refuse SUM, and extreme-range means can lose small residuals. Optimized faer contractions retain backend summation. The new reduction and stride regressions await consolidated validation and performance measurements.

NPY and NPZ decoding now share a bounded streaming decoder: validate the header, declared byte size and remaining element budget before allocating numerical data; read payload chunks of at most 8 KiB directly into the finite Float64 result. NPZ no longer needs a full extra decompressed entry buffer. The compressed archive, accumulated results, ZIP implementation scratch space and allocator overhead still contribute to peak RAM. EOF/CRC verification remains mandatory; new regressions are pending batch validation.

Worksheet work accounting reserves existing output/hash costs before known-size construction, broadcast, elementwise and contraction kernels. Mean fallback passes and legacy-envelope decoding receive additional charges. Budget refusal can precede a numerical-domain error when insufficient work remains. Per-cell work units are estimates, not CPU time limits; this change awaits validation.
