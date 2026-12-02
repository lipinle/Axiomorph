use crate::{Result, Tensor, TensorError, shape};
use faer::Mat;
use ndarray::IxDyn;

fn dims(t: &Tensor, axes: &[usize]) -> Vec<usize> {
    axes.iter().map(|&i| t.shape()[i]).collect()
}

pub(crate) fn contract(a: &Tensor, b: &Tensor, left: &[usize], right: &[usize]) -> Result<Tensor> {
    shape::axes(a.rank(), left)?;
    shape::axes(b.rank(), right)?;
    if left.len() != right.len() || dims(a, left) != dims(b, right) {
        return Err(TensorError::Mismatch);
    }
    let af: Vec<_> = (0..a.rank()).filter(|i| !left.contains(i)).collect();
    let bf: Vec<_> = (0..b.rank()).filter(|i| !right.contains(i)).collect();
    let mut out = dims(a, &af);
    out.extend(dims(b, &bf));
    let n = shape::size(&out)?;
    let m = shape::size(&dims(a, &af))?;
    let k = shape::size(&dims(a, left))?;
    let p = shape::size(&dims(b, &bf))?;
    if n.checked_mul(k).is_none_or(|work| work > shape::MAX_CONTRACTION_WORK) {
        return Err(TensorError::Budget);
    }
    let mut ao = af;
    ao.extend_from_slice(left);
    let mut bo = right.to_vec();
    bo.extend(bf);
    // Bound explicit temporary matrix payloads before allocation. Backend scratch
    // and allocator overhead are additional, not covered by this estimate.
    const MAX_EXPLICIT_ELEMENTS: usize = 24 * 1024 * 1024;
    if a.len().checked_add(b.len()).and_then(|v| v.checked_add(n * 2)).is_none_or(|v| v > MAX_EXPLICIT_ELEMENTS) {
        return Err(TensorError::Budget);
    }
    // Index permuted views directly into faer's column-major matrices. Do not
    // materialize a separate row-major copy of each reordered operand.
    let av = a.view()?.permuted_axes(IxDyn(&ao)).into_shape_with_order((m, k));
    let bv = b.view()?.permuted_axes(IxDyn(&bo)).into_shape_with_order((k, p));
    // Noncontiguous permutations cannot always be reshaped without copying.
    // Fall back to bounded index decoding instead of allocating those copies.
    let av = match av {
        Ok(v) => v,
        Err(_) => return contract_permuted(a, b, &ao, &bo, [m, k, p], &out),
    };
    let bv = match bv {
        Ok(v) => v,
        Err(_) => return contract_permuted(a, b, &ao, &bo, [m, k, p], &out),
    };
    let am = Mat::<f64>::from_fn(m, k, |i, j| av[(i, j)]);
    let bm = Mat::<f64>::from_fn(k, p, |i, j| bv[(i, j)]);
    let product = &am * &bm;
    drop(am);
    drop(bm);
    let mut values = Vec::new();
    values.try_reserve_exact(n).map_err(|_| TensorError::Budget)?;
    for i in 0..m {
        for j in 0..p {
            values.push(product[(i, j)]);
        }
    }
    Tensor::from_values(&out, values)
}

// Convert a linear index in a permuted shape back to the original row-major
// address. Every dimension has already passed shape validation.
fn permuted_offset(mut index: usize, axes: &[usize], dims: &[usize], strides: &[usize]) -> usize {
    let mut offset = 0;
    for &axis in axes.iter().rev() {
        offset += (index % dims[axis]) * strides[axis];
        index /= dims[axis];
    }
    offset
}

fn strides(dims: &[usize]) -> Vec<usize> {
    let mut stride = 1;
    let mut out = vec![1; dims.len()];
    for (i, &d) in dims.iter().enumerate().rev() {
        out[i] = stride;
        stride *= d;
    }
    out
}

fn contract_permuted(a: &Tensor, b: &Tensor, ao: &[usize], bo: &[usize], sizes: [usize; 3], out: &[usize]) -> Result<Tensor> {
    let [m, k, p] = sizes;
    let sa = strides(a.shape());
    let sb = strides(b.shape());
    let am = Mat::<f64>::from_fn(m, k, |i, j| a.data.values()[permuted_offset(i * k + j, ao, a.shape(), &sa)]);
    let bm = Mat::<f64>::from_fn(k, p, |i, j| b.data.values()[permuted_offset(i * p + j, bo, b.shape(), &sb)]);
    let product = &am * &bm;
    drop(am);
    drop(bm);
    let mut values = Vec::new();
    values.try_reserve_exact(shape::size(out)?).map_err(|_| TensorError::Budget)?;
    for i in 0..m {
        for j in 0..p {
            values.push(product[(i, j)]);
        }
    }
    Tensor::from_values(out, values)
}

/// Internal optimized two-input einsum subset: each operand uses unique ASCII labels, shared labels
/// must be contracted, and the output contains every free label exactly once.
/// Examples: "ij,jk->ik", "ijk,kl->ijl", "i,i->", "i,j->ji".
/// Public einsum normalizes implicit output and routes diagonal/batch/reduction cases through its general kernel.
pub(crate) fn simple_einsum(expression: &str, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let invalid = || TensorError::Einsum(expression.chars().take(128).collect());
    if expression.len() > 128 {
        return Err(TensorError::Einsum("expression too long".into()));
    }
    let expr: String = expression.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let (input, output) = expr.split_once("->").ok_or_else(invalid)?;
    let (lhs, rhs) = input.split_once(',').ok_or_else(invalid)?;
    let valid = |s: &str| s.bytes().enumerate().all(|(i, c)| c.is_ascii_alphabetic() && !s.as_bytes()[..i].contains(&c));
    if !valid(lhs) || !valid(rhs) || !valid(output) || lhs.len() != a.rank() || rhs.len() != b.rank() {
        return Err(invalid());
    }
    let mut left = Vec::new();
    let mut right = Vec::new();
    let mut free = Vec::new();
    for (i, c) in lhs.bytes().enumerate() {
        if let Some(j) = rhs.bytes().position(|x| x == c) {
            left.push(i);
            right.push(j);
        } else {
            free.push(c);
        }
    }
    free.extend(rhs.bytes().filter(|c| !lhs.as_bytes().contains(c)));
    if free.len() != output.len() {
        return Err(invalid());
    }
    let order: Vec<usize> = output.bytes().map(|c| free.iter().position(|&x| x == c).ok_or_else(invalid)).collect::<Result<_>>()?;
    let result = a.contract(b, &left, &right)?;
    if order.iter().copied().eq(0..order.len()) { Ok(result) } else { result.permute(&order) }
}
