//! Worksheet bridge: AXT2 handles resolve only against the owning workbook's tensor pool.
//! Legacy AXT1 envelopes remain readable; new results always use workbook-owned Float64 buffers.
use crate::util::{A, R};
use crate::{Arg, Ctx, FnSpec};
use axiomorph_tensor::{BinaryOp, Tensor, TensorError, UnaryOp, einsum_many};
use gridcraft_core::{Array, CellError, Value};

const PREFIX: &str = "AXT1|";
const LIMIT: usize = axiomorph_tensor::MAX_ELEMENTS;
const LEGACY_LIMIT: usize = 1900;
const SPILL_LIMIT: usize = 1_000_000;
const TEXT_LIMIT: usize = 32767;
const HEAVY_WORK: u64 = 20_000_000;

fn map_error(e: TensorError) -> CellError {
    match e {
        TensorError::Budget | TensorError::NonFinite | TensorError::Singular | TensorError::Convergence => CellError::Num,
        TensorError::Index => CellError::Ref,
        _ => CellError::Value,
    }
}

fn charge(c: &mut dyn Ctx, units: u64) -> R<()> {
    if c.spend_tensor_work(units) { Ok(()) } else { Err(CellError::Calc) }
}

fn at(a: &[Arg], i: usize) -> R<&Value> {
    let v = &a.get(i).ok_or(CellError::Value)?.value;
    if let Value::Error(e) = v { Err(*e) } else { Ok(v) }
}

fn single(mut v: &Value) -> R<&Value> {
    // Host-provided arrays can be nested. Bound unwrapping without recursion.
    for _ in 0..64 {
        match v {
            Value::Array(a) if a.data.len() == 1 => v = a.data.first().ok_or(CellError::Value)?,
            Value::Array(_) => return Err(CellError::Value),
            Value::Error(e) => return Err(*e),
            x => return Ok(x),
        }
    }
    Err(CellError::Value)
}

fn numeric(v: &Value) -> R<f64> {
    match single(v)? {
        Value::Number(x) if x.is_finite() => Ok(*x),
        _ => Err(CellError::Value),
    }
}

fn integer(v: &Value) -> R<usize> {
    let x = numeric(v)?;
    if x < 0. || x.fract() != 0. || x > LIMIT as f64 {
        return Err(CellError::Value);
    }
    Ok(x as usize)
}

fn axis(v: &Value) -> R<usize> {
    integer(v)?.checked_sub(1).ok_or(CellError::Ref)
}

fn checked_shape(dims: &[usize]) -> R<usize> {
    if dims.len() > axiomorph_tensor::MAX_RANK || dims.contains(&0) {
        return Err(CellError::Value);
    }
    dims.iter().try_fold(1_usize, |n, &d| n.checked_mul(d).filter(|&v| v <= LIMIT).ok_or(CellError::Num))
}

fn parse_dims(s: &str) -> R<Vec<usize>> {
    if s.is_empty() || s == "[]" {
        return Ok(Vec::new());
    }
    if s.len() > 160 {
        return Err(CellError::Value);
    }
    s.split(',')
        .map(|x| {
            let n = x.trim().parse::<usize>().map_err(|_| CellError::Value)?;
            if n == 0 || n > LIMIT { Err(CellError::Num) } else { Ok(n) }
        })
        .collect()
}

fn dimensions(v: &Value) -> R<Vec<usize>> {
    let d = match v {
        Value::Text(s) => parse_dims(s)?,
        Value::Array(a) => {
            if a.data.len() > axiomorph_tensor::MAX_RANK {
                return Err(CellError::Value);
            }
            a.data.iter().map(integer).collect::<R<Vec<_>>>()?
        }
        _ => vec![integer(v)?],
    };
    checked_shape(&d)?;
    Ok(d)
}

fn encode_precharged(t: &Tensor, c: &mut dyn Ctx) -> R<Value> {
    Ok(Value::from(c.tensor_put(t.buffer())?))
}

fn encode(t: &Tensor, c: &mut dyn Ctx) -> R<Value> {
    let n = checked_shape(t.shape())?;
    charge(c, (n as u64) * 2)?;
    encode_precharged(t, c)
}

// Charge both the kernel and the existing output/hash cost before allocating
// a known-size result. A failed charge must not enter the numerical kernel.
fn charge_output(c: &mut dyn Ctx, n: usize) -> R<()> {
    charge(c, (n as u64) * 3)
}

fn decode(s: &str) -> R<Tensor> {
    if s.len() > TEXT_LIMIT || !s.is_ascii() {
        return Err(CellError::Value);
    }
    let (dims, data) = s.strip_prefix(PREFIX).and_then(|s| s.split_once('|')).ok_or(CellError::Value)?;
    let dims = parse_dims(dims)?;
    let n = checked_shape(&dims)?;
    if n > LEGACY_LIMIT || data.len() != n * 16 {
        return Err(CellError::Value);
    }
    let mut v = Vec::with_capacity(n);
    for chunk in data.as_bytes().as_chunks::<16>().0 {
        let hex = std::str::from_utf8(chunk).map_err(|_| CellError::Value)?;
        let bits = u64::from_str_radix(hex, 16).map_err(|_| CellError::Value)?;
        v.push(f64::from_bits(bits));
    }
    Tensor::from_values(&dims, v).map_err(map_error)
}

/// Strict conversion: numeric cells/ranges or our explicit versioned envelope only.
fn load(c: &mut dyn Ctx, v: &Value) -> R<Tensor> {
    match v {
        Value::Text(s) if s.starts_with(gridcraft_core::TENSOR_REFERENCE_PREFIX) => {
            let data = c.tensor_get(s).ok_or(CellError::Ref)?;
            charge(c, data.len() as u64)?;
            Ok(Tensor::from_buffer(data))
        }
        Value::Text(s) => {
            // Legacy envelopes are small, but repeated decoding still costs work.
            charge(c, s.len().min(TEXT_LIMIT) as u64)?;
            decode(s)
        }
        Value::Array(a) if a.data.len() == 1 && matches!(a.data.first(), Some(Value::Text(_))) => load(c, single(v)?),
        Value::Array(a) => {
            let dims = [a.rows, a.cols];
            if checked_shape(&dims)? != a.data.len() {
                return Err(CellError::Value);
            }
            charge(c, a.data.len() as u64)?;
            let values = a.data.iter().map(numeric).collect::<R<Vec<_>>>()?;
            Tensor::from_values(&dims, values).map_err(map_error)
        }
        _ => Tensor::scalar(numeric(v)?).map_err(map_error),
    }
}

fn construct(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    if a.len() == 2 { encode(&t.reshape(&dimensions(at(a, 1)?)?).map_err(map_error)?, c) } else { encode(&t, c) }
}

fn full(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let dims = dimensions(at(a, 0)?)?;
    let value = numeric(at(a, 1)?)?;
    charge_output(c, checked_shape(&dims)?)?;
    encode_precharged(&Tensor::full(&dims, value).map_err(map_error)?, c)
}

fn reshape(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    encode(&load(c, at(a, 0)?)?.reshape(&dimensions(at(a, 1)?)?).map_err(map_error)?, c)
}

fn shape_fn(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    Ok(Value::from(if t.rank() == 0 { "[]".into() } else { t.shape().iter().map(usize::to_string).collect::<Vec<_>>().join(",") }))
}

fn rank(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    Ok(Value::number(load(c, at(a, 0)?)?.rank() as f64))
}
fn get(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    let indices = a[1..].iter().map(|v| axis(&v.value)).collect::<R<Vec<_>>>()?;
    Ok(Value::number(t.get(&indices).map_err(map_error)?))
}

fn to_array(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    let (r, k) = match t.shape() {
        [] => return Ok(Value::number(t.get(&[]).map_err(map_error)?)),
        [n] => (1, *n),
        [r, k] => (*r, *k),
        _ => return Err(CellError::Value),
    };
    if r > gridcraft_core::MAX_ROWS as usize || k > gridcraft_core::MAX_COLS as usize || t.len() > SPILL_LIMIT {
        return Err(CellError::Num);
    }
    let v = t.buffer().values().iter().copied().map(Value::number).collect();
    Ok(Array::new(r, k, v).ok_or(CellError::Value)?.into())
}

fn values(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    if t.len() > gridcraft_core::MAX_COLS as usize {
        return Err(CellError::Num);
    }
    Ok(Array::row(t.buffer().values().iter().copied().map(Value::number).collect()).into())
}

fn slice(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    let start = axis(at(a, 2)?)?;
    let end = integer(at(a, 3)?)?; // inclusive one-based end == exclusive zero-based end
    let step = if a.len() == 5 { integer(at(a, 4)?)? } else { 1 };
    encode(&t.slice_step(axis(at(a, 1)?)?, start, end, step).map_err(map_error)?, c)
}

fn transpose(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    encode(&load(c, at(a, 0)?)?.transpose().map_err(map_error)?, c)
}

fn permute(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    let axes = a[1..].iter().map(|v| axis(&v.value)).collect::<R<Vec<_>>>()?;
    encode(&t.permute(&axes).map_err(map_error)?, c)
}

fn broadcast(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let dims = dimensions(at(a, 1)?)?;
    charge_output(c, checked_shape(&dims)?)?;
    encode_precharged(&load(c, at(a, 0)?)?.broadcast_to(&dims).map_err(map_error)?, c)
}

fn binary(a: &[Arg], c: &mut dyn Ctx, op: BinaryOp) -> R<Value> {
    charge(c, 65536)?;
    let x = load(c, at(a, 0)?)?;
    let y = load(c, at(a, 1)?)?;
    charge_output(c, checked_shape(&x.broadcast_shape(&y).map_err(map_error)?)?)?;
    if matches!(op, BinaryOp::Divide) && y.buffer().values().contains(&0.) {
        return Err(CellError::Div0);
    }
    encode_precharged(&x.binary(&y, op).map_err(map_error)?, c)
}
fn add(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    binary(a, c, BinaryOp::Add)
}
fn sub(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    binary(a, c, BinaryOp::Subtract)
}
fn mul(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    binary(a, c, BinaryOp::Multiply)
}
fn div(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    binary(a, c, BinaryOp::Divide)
}
fn pow(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    binary(a, c, BinaryOp::Power)
}
fn unary(a: &[Arg], c: &mut dyn Ctx, op: UnaryOp) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    charge_output(c, t.len())?;
    encode_precharged(&t.unary(op).map_err(map_error)?, c)
}
fn sqrt(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Sqrt)
}
fn abs(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Abs)
}
fn square(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Square)
}
fn exp(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Exp)
}
fn ln(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Ln)
}
fn sin(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Sin)
}
fn cos(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Cos)
}
fn tan(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Tan)
}
fn negate(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Negate)
}
fn floor(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Floor)
}
fn ceil(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Ceil)
}
fn round(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    unary(a, c, UnaryOp::Round)
}

fn min(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    if a.len() == 2 { encode(&t.min_axis(axis(at(a, 1)?)?).map_err(map_error)?, c) } else { Ok(Value::number(t.min())) }
}

fn max(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    if a.len() == 2 { encode(&t.max_axis(axis(at(a, 1)?)?).map_err(map_error)?, c) } else { Ok(Value::number(t.max())) }
}

fn identity(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    let n = integer(at(a, 0)?)?;
    charge(c, 65536)?;
    charge_output(c, checked_shape(&[n, n])?)?;
    encode_precharged(&Tensor::identity(n).map_err(map_error)?, c)
}

fn diagonal(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    encode(&load(c, at(a, 0)?)?.diagonal().map_err(map_error)?, c)
}

fn trace(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    Ok(Value::number(load(c, at(a, 0)?)?.trace().map_err(map_error)?))
}

fn flatten(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    encode(&load(c, at(a, 0)?)?.flatten().map_err(map_error)?, c)
}

fn cholesky(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    let t = load(c, at(a, 0)?)?;
    charge_factor(c, &t, 0)?;
    charge(c, 2 * t.len() as u64)?;
    encode_precharged(&t.cholesky().map_err(map_error)?, c)
}

fn pinv(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    let rtol = numeric(at(a, 1)?)?;
    let t = load(c, at(a, 0)?)?;
    charge_factor(c, &t, 0)?;
    charge_factor(c, &t, 0)?;
    charge(c, 2 * t.len() as u64)?;
    encode_precharged(&t.pseudoinverse(rtol).map_err(map_error)?, c)
}

fn sum(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    if a.len() == 2 { encode(&t.sum_axis(axis(at(a, 1)?)?).map_err(map_error)?, c) } else { Ok(Value::number(t.sum().map_err(map_error)?)) }
}
fn mean(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, 65536)?;
    let t = load(c, at(a, 0)?)?;
    // The compensated mean may need a second scan plus a normalized pass.
    charge(c, (t.len() as u64) * 2)?;
    if a.len() == 2 { encode(&t.mean_axis(axis(at(a, 1)?)?).map_err(map_error)?, c) } else { Ok(Value::number(t.mean().map_err(map_error)?)) }
}

fn matmul(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, HEAVY_WORK)?;
    let x = load(c, at(a, 0)?)?;
    let y = load(c, at(a, 1)?)?;
    if let ([m, k], [j, n]) = (x.shape(), y.shape()) {
        if k != j {
            return Err(CellError::Value);
        }
        let out = checked_shape(&[*m, *n])?;
        charge(c, (out as u64).saturating_mul(*k as u64 + 2))?;
    } else {
        return Err(CellError::Value);
    }
    encode_precharged(&x.matmul(&y).map_err(map_error)?, c)
}

fn einsum(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    charge(c, HEAVY_WORK)?;
    let expr = single(at(a, 0)?)?.as_text().ok_or(CellError::Value)?;
    let operands = a[1..].iter().map(|x| load(c, &x.value)).collect::<R<Vec<_>>>()?;
    // Bound the union of labels before entering the kernel, including the two-input fast path.
    if expr.len() > 256 || !expr.is_ascii() {
        return Err(CellError::Value);
    }
    let mut compact: String = expr.chars().filter(|x| !x.is_ascii_whitespace()).collect();
    if !compact.contains("->") {
        let mut counts = [0_usize; 128];
        for k in compact.bytes().filter(|&k| k != b',') {
            if !k.is_ascii_alphabetic() {
                return Err(CellError::Value);
            }
            counts[usize::from(k)] += 1;
        }
        let output: String = (b'A'..=b'Z').chain(b'a'..=b'z').filter(|&k| counts[usize::from(k)] == 1).map(char::from).collect();
        compact.push_str("->");
        compact.push_str(&output);
    }
    let (input, out) = compact.split_once("->").ok_or(CellError::Value)?;
    let terms: Vec<_> = input.split(',').collect();
    if terms.len() != operands.len() {
        return Err(CellError::Value);
    }
    let mut dims = [0_usize; 128];
    for (term, t) in terms.iter().zip(&operands) {
        if term.len() != t.rank() {
            return Err(CellError::Value);
        }
        for (k, &d) in term.bytes().zip(t.shape()) {
            if !k.is_ascii_alphabetic() {
                return Err(CellError::Value);
            }
            let x = &mut dims[k as usize];
            if *x != 0 && *x != d {
                return Err(CellError::Value);
            }
            *x = d;
        }
    }
    let output: Vec<_> = out
        .bytes()
        .map(|k| if k.is_ascii_alphabetic() && dims[k as usize] > 0 { Ok(dims[k as usize]) } else { Err(CellError::Value) })
        .collect::<R<_>>()?;
    let output_len = checked_shape(&output)?;
    let work = dims.iter().filter(|&&x| x > 0).try_fold(1_usize, |n, &d| n.checked_mul(d).filter(|&v| v <= 2_000_000).ok_or(CellError::Num))?;
    if work > 2_000_000 {
        return Err(CellError::Num);
    }
    charge(c, (output_len as u64) * 2)?;
    let refs: Vec<_> = operands.iter().collect();
    encode_precharged(&einsum_many(expr, &refs).map_err(map_error)?, c)
}
// Charge estimated factorization work before starting the native backend.
fn charge_factor(c: &mut dyn Ctx, t: &Tensor, rhs_cols: usize) -> R<()> {
    let [m, n] = t.shape() else { return Err(CellError::Value) };
    let m = *m as u64;
    let n = *n as u64;
    let factor = m.saturating_mul(n).saturating_mul(m.min(n));
    let solve = n.saturating_mul(n).saturating_mul(rhs_cols as u64);
    charge(c, HEAVY_WORK.max(factor.saturating_add(solve)))
}

fn qr(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    let part = single(at(a, 1)?)?.as_text().ok_or(CellError::Value)?;
    if !matches!(part, "Q" | "R" | "q" | "r") {
        return Err(CellError::Value);
    }
    let t = load(c, at(a, 0)?)?;
    charge_factor(c, &t, 0)?;
    let [m, n] = t.shape() else { return Err(CellError::Value) };
    let output = *m.min(n) * if part.eq_ignore_ascii_case("Q") { *m } else { *n };
    charge(c, 2 * output as u64)?;
    let factors = t.qr().map_err(map_error)?;
    encode_precharged(if part.eq_ignore_ascii_case("Q") { &factors.q } else { &factors.r }, c)
}

fn svd(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    let part = single(at(a, 1)?)?.as_text().ok_or(CellError::Value)?;
    if !matches!(part, "U" | "S" | "V" | "u" | "s" | "v") {
        return Err(CellError::Value);
    }
    let t = load(c, at(a, 0)?)?;
    charge_factor(c, &t, 0)?;
    let [m, n] = t.shape() else { return Err(CellError::Value) };
    let k = *m.min(n);
    if part.eq_ignore_ascii_case("S") {
        charge(c, 2 * k as u64)?;
        return encode_precharged(&t.singular_values().map_err(map_error)?, c);
    }
    let output = k * if part.eq_ignore_ascii_case("U") { *m } else { *n };
    charge(c, 2 * output as u64)?;
    let factors = t.svd().map_err(map_error)?;
    encode_precharged(if part.eq_ignore_ascii_case("U") { &factors.u } else { &factors.v }, c)
}

fn matrix_rank(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    let rtol = numeric(at(a, 1)?)?;
    let t = load(c, at(a, 0)?)?;
    charge_factor(c, &t, 0)?;
    Ok(Value::number(t.matrix_rank(rtol).map_err(map_error)? as f64))
}

fn norm(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    let t = load(c, at(a, 0)?)?;
    charge(c, 65536 + 2 * t.len() as u64)?;
    Ok(Value::number(t.frobenius_norm().map_err(map_error)?))
}

fn rcond(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    let t = load(c, at(a, 0)?)?;
    charge_factor(c, &t, 0)?;
    Ok(Value::number(t.reciprocal_condition_2().map_err(map_error)?))
}

fn inv(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    let t = load(c, at(a, 0)?)?;
    let cols = t.shape().first().copied().ok_or(CellError::Value)?;
    charge_factor(c, &t, cols)?;
    charge(c, 2 * t.len() as u64)?;
    encode_precharged(&t.inverse().map_err(map_error)?, c)
}
fn det(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    let t = load(c, at(a, 0)?)?;
    charge_factor(c, &t, 0)?;
    Ok(Value::number(t.determinant().map_err(map_error)?))
}
fn solve(a: &[Arg], c: &mut dyn Ctx) -> R<Value> {
    let t = load(c, at(a, 0)?)?;
    let rhs = load(c, at(a, 1)?)?;
    let cols = match rhs.shape() {
        [_] => 1,
        [_, n] => *n,
        _ => return Err(CellError::Value),
    };
    charge_factor(c, &t, cols)?;
    charge(c, 2 * rhs.len() as u64)?;
    encode_precharged(&t.solve(&rhs).map_err(map_error)?, c)
}

pub(crate) fn specs() -> Vec<FnSpec> {
    vec![
        f!("TENSOR", 1, 2, MathTrig, A, "TENSOR(values, [shape])", "Create a bounded tensor from numeric cells or a scalar.", construct),
        f!("TENSOR.FULL", 2, 2, MathTrig, A, "TENSOR.FULL(shape, value)", "Create a constant tensor.", full),
        f!("TENSOR.SHAPE", 1, 1, MathTrig, A, "TENSOR.SHAPE(tensor)", "Return comma-separated dimensions.", shape_fn),
        f!("TENSOR.RANK", 1, 1, MathTrig, A, "TENSOR.RANK(tensor)", "Number of axes.", rank),
        f!("TENSOR.GET", 1, 17, MathTrig, A, "TENSOR.GET(tensor, [index1, ...])", "Read a scalar using one-based indices.", get),
        f!("TENSOR.ARRAY", 1, 1, MathTrig, A, "TENSOR.ARRAY(tensor)", "Convert a rank-zero, one or two tensor to ordinary cells.", to_array),
        f!("TENSOR.VALUES", 1, 1, MathTrig, A, "TENSOR.VALUES(tensor)", "Flatten to a row of ordinary numbers.", values),
        f!("TENSOR.RESHAPE", 2, 2, MathTrig, A, "TENSOR.RESHAPE(tensor, shape)", "Change dimensions in row-major order.", reshape),
        f!("TENSOR.SLICE", 4, 5, MathTrig, A, "TENSOR.SLICE(tensor, axis, first, last, [step])", "Inclusive one-based slice.", slice),
        f!("TENSOR.TRANSPOSE", 1, 1, MathTrig, A, "TENSOR.TRANSPOSE(tensor)", "Reverse axis order.", transpose),
        f!("TENSOR.PERMUTE", 1, 17, MathTrig, A, "TENSOR.PERMUTE(tensor, [axis1, ...])", "Reorder axes (one-based).", permute),
        f!("TENSOR.BROADCAST", 2, 2, MathTrig, A, "TENSOR.BROADCAST(tensor, shape)", "Broadcast to a compatible shape.", broadcast),
        f!("TENSOR.ADD", 2, 2, MathTrig, A, "TENSOR.ADD(a,b)", "Broadcasted addition.", add),
        f!("TENSOR.SUB", 2, 2, MathTrig, A, "TENSOR.SUB(a,b)", "Broadcasted subtraction.", sub),
        f!("TENSOR.MUL", 2, 2, MathTrig, A, "TENSOR.MUL(a,b)", "Broadcasted elementwise multiplication.", mul),
        f!("TENSOR.DIV", 2, 2, MathTrig, A, "TENSOR.DIV(a,b)", "Broadcasted division.", div),
        f!("TENSOR.POW", 2, 2, MathTrig, A, "TENSOR.POW(a,b)", "Broadcasted exponentiation.", pow),
        f!("TENSOR.SQRT", 1, 1, MathTrig, A, "TENSOR.SQRT(tensor)", "Elementwise square root.", sqrt),
        f!("TENSOR.ABS", 1, 1, MathTrig, A, "TENSOR.ABS(tensor)", "Absolute value elementwise.", abs),
        f!("TENSOR.SQUARE", 1, 1, MathTrig, A, "TENSOR.SQUARE(tensor)", "Square elementwise.", square),
        f!("TENSOR.EXP", 1, 1, MathTrig, A, "TENSOR.EXP(tensor)", "Exponential elementwise.", exp),
        f!("TENSOR.LN", 1, 1, MathTrig, A, "TENSOR.LN(tensor)", "Natural logarithm elementwise.", ln),
        f!("TENSOR.SIN", 1, 1, MathTrig, A, "TENSOR.SIN(tensor)", "Sine (radians) elementwise.", sin),
        f!("TENSOR.COS", 1, 1, MathTrig, A, "TENSOR.COS(tensor)", "Cosine (radians) elementwise.", cos),
        f!("TENSOR.TAN", 1, 1, MathTrig, A, "TENSOR.TAN(tensor)", "Tangent (radians) elementwise.", tan),
        f!("TENSOR.NEGATE", 1, 1, MathTrig, A, "TENSOR.NEGATE(tensor)", "Negation elementwise.", negate),
        f!("TENSOR.FLOOR", 1, 1, MathTrig, A, "TENSOR.FLOOR(tensor)", "Floor elementwise.", floor),
        f!("TENSOR.CEIL", 1, 1, MathTrig, A, "TENSOR.CEIL(tensor)", "Ceiling elementwise.", ceil),
        f!("TENSOR.ROUND", 1, 1, MathTrig, A, "TENSOR.ROUND(tensor)", "Round to nearest integer elementwise.", round),
        f!("TENSOR.MIN", 1, 2, MathTrig, A, "TENSOR.MIN(tensor, [axis])", "Minimum value or reduction along one axis.", min),
        f!("TENSOR.MAX", 1, 2, MathTrig, A, "TENSOR.MAX(tensor, [axis])", "Maximum value or reduction along one axis.", max),
        f!("TENSOR.IDENTITY", 1, 1, MathTrig, A, "TENSOR.IDENTITY(n)", "Square identity matrix.", identity),
        f!("TENSOR.DIAGONAL", 1, 1, MathTrig, A, "TENSOR.DIAGONAL(matrix)", "Main diagonal of a matrix.", diagonal),
        f!("TENSOR.TRACE", 1, 1, MathTrig, A, "TENSOR.TRACE(matrix)", "Sum of the square matrix diagonal.", trace),
        f!("TENSOR.FLATTEN", 1, 1, MathTrig, A, "TENSOR.FLATTEN(tensor)", "Shared row-major rank-one tensor.", flatten),
        f!("TENSOR.CHOLESKY", 1, 1, MathTrig, A, "TENSOR.CHOLESKY(matrix)", "Lower factor of a symmetric positive-definite matrix.", cholesky),
        f!("TENSOR.PINV", 2, 2, MathTrig, A, "TENSOR.PINV(matrix, rtol)", "Truncated-SVD pseudoinverse at relative tolerance.", pinv),
        f!("TENSOR.SUM", 1, 2, MathTrig, A, "TENSOR.SUM(tensor, [axis])", "Sum all values or reduce one axis.", sum),
        f!("TENSOR.MEAN", 1, 2, MathTrig, A, "TENSOR.MEAN(tensor, [axis])", "Mean of all values or one axis.", mean),
        f!("TENSOR.MATMUL", 2, 2, MathTrig, A, "TENSOR.MATMUL(a,b)", "Matrix product.", matmul),
        f!(
            "TENSOR.EINSUM",
            2,
            5,
            MathTrig,
            A,
            "TENSOR.EINSUM(expression, a, [b, c, d])",
            "Einstein summation with explicit or implicit output.",
            einsum
        ),
        f!("TENSOR.INVERSE", 1, 1, MathTrig, A, "TENSOR.INVERSE(matrix)", "Matrix inverse.", inv),
        f!("TENSOR.DET", 1, 1, MathTrig, A, "TENSOR.DET(matrix)", "Matrix determinant.", det),
        f!("TENSOR.QR", 2, 2, MathTrig, A, "TENSOR.QR(matrix, part)", "Thin QR: select Q or R.", qr),
        f!("TENSOR.SVD", 2, 2, MathTrig, A, "TENSOR.SVD(matrix, part)", "Thin SVD: select U, S or V (A = U diag(S) V transpose).", svd),
        f!(
            "TENSOR.MATRIXRANK",
            2,
            2,
            MathTrig,
            A,
            "TENSOR.MATRIXRANK(matrix, rtol)",
            "Numerical matrix rank at explicit relative tolerance.",
            matrix_rank
        ),
        f!("TENSOR.NORM", 1, 1, MathTrig, A, "TENSOR.NORM(tensor)", "Stable Frobenius norm.", norm),
        f!(
            "TENSOR.RCOND",
            1,
            1,
            MathTrig,
            A,
            "TENSOR.RCOND(matrix)",
            "Reciprocal spectral condition number; near zero indicates sensitivity.",
            rcond
        ),
        f!("TENSOR.SOLVE", 2, 2, MathTrig, A, "TENSOR.SOLVE(matrix, rhs)", "Solve a linear system.", solve),
    ]
}

/// Only the explicit validated envelope is accepted by cross-workbook snapshot links.
pub(crate) fn valid_payload(text: &str) -> bool {
    decode(text).is_ok()
}
