use crate::{Result, Tensor, TensorError, shape};
use faer::Mat;
use ndarray::IxDyn;
use std::borrow::Cow;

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
    // Flatten only after reordering axes; ndarray's logical iteration order is row-major.
    let av_view = a.view().permuted_axes(IxDyn(&ao));
    let bv_view = b.view().permuted_axes(IxDyn(&bo));
    let av: Cow<'_, [f64]> = match av_view.as_slice() {
        Some(v) => Cow::Borrowed(v),
        None => Cow::Owned(av_view.iter().copied().collect()),
    };
    let bv: Cow<'_, [f64]> = match bv_view.as_slice() {
        Some(v) => Cow::Borrowed(v),
        None => Cow::Owned(bv_view.iter().copied().collect()),
    };
    let am = Mat::<f64>::from_fn(m, k, |i, j| av[i * k + j]);
    let bm = Mat::<f64>::from_fn(k, p, |i, j| bv[i * p + j]);
    drop(av);
    drop(bv);
    let product = &am * &bm;
    let mut values = Vec::with_capacity(n);
    for i in 0..m {
        for j in 0..p {
            values.push(product[(i, j)]);
        }
    }
    Tensor::from_values(&out, values)
}

/// Explicit two-input einsum subset: each operand uses unique ASCII labels, shared labels
/// must be contracted, and the output contains every free label exactly once.
/// Examples: "ij,jk->ik", "ijk,kl->ijl", "i,i->", "i,j->ji".
/// No ellipsis, diagonal extraction, implicit outputs or retained batch labels yet.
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
