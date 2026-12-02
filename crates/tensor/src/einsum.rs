//! Bounded Einstein summation for one to four inputs.
//! Optimized two-input contractions use faer. Other expressions use a fixed-order
//! reference kernel with independent output elements distributed by Rayon.
use crate::{Result, Tensor, TensorError, shape};
use rayon::prelude::*;

const MAX_OPERANDS: usize = 4;
const LABELS: usize = 52;
const GENERAL_WORK_LIMIT: usize = 20_000_000;

fn label(c: u8) -> Option<usize> {
    match c {
        b'a'..=b'z' => Some((c - b'a') as usize),
        b'A'..=b'Z' => Some(26 + (c - b'A') as usize),
        _ => None,
    }
}

fn decode(mut linear: usize, axes: &[usize], dims: &[usize; LABELS], coords: &mut [usize; LABELS]) {
    for &axis in axes.iter().rev() {
        coords[axis] = linear % dims[axis];
        linear /= dims[axis];
    }
}

pub fn einsum(expression: &str, a: &Tensor, b: &Tensor) -> Result<Tensor> {
    einsum_many(expression, &[a, b])
}

/// Supports explicit and implicit output, repeated labels within operands, retained shared labels,
/// scalar terms and single-input reductions. Equal labels require equal dimensions.
/// Implicit output follows NumPy's ASCII-sorted singly-occurring labels.
/// Ellipsis and broadcasting unequal labeled axes are not supported.
pub fn einsum_many(expression: &str, operands: &[&Tensor]) -> Result<Tensor> {
    let invalid = || TensorError::Einsum("expected ASCII labels and optional explicit output".into());
    if expression.len() > 256 || operands.is_empty() || operands.len() > MAX_OPERANDS {
        return Err(invalid());
    }
    let mut expr: String = expression.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    if !expr.contains("->") {
        let mut counts = [0_usize; 128];
        for c in expr.bytes().filter(|&c| c != b',') {
            if label(c).is_none() {
                return Err(invalid());
            }
            counts[usize::from(c)] += 1;
        }
        let output: String = (b'A'..=b'Z').chain(b'a'..=b'z').filter(|&c| counts[usize::from(c)] == 1).map(char::from).collect();
        expr.push_str("->");
        expr.push_str(&output);
    }
    let (input, output) = expr.split_once("->").ok_or_else(invalid)?;
    let terms: Vec<_> = input.split(',').collect();
    if terms.len() != operands.len() {
        return Err(invalid());
    }
    let mut dims = [0_usize; LABELS];
    let mut maps = Vec::new();
    for (&term, &tensor) in terms.iter().zip(operands) {
        if term.len() != tensor.rank() {
            return Err(invalid());
        }
        let mut ids = Vec::new();
        for (&d, c) in tensor.shape().iter().zip(term.bytes()) {
            let id = label(c).ok_or_else(invalid)?;
            if dims[id] != 0 && dims[id] != d {
                return Err(TensorError::Mismatch);
            }
            dims[id] = d;
            ids.push(id);
        }
        maps.push(ids);
    }
    let mut out_axes = Vec::new();
    for c in output.bytes() {
        let id = label(c).ok_or_else(invalid)?;
        if dims[id] == 0 || out_axes.contains(&id) {
            return Err(invalid());
        }
        out_axes.push(id);
    }
    let out_shape: Vec<_> = out_axes.iter().map(|&i| dims[i]).collect();
    let n = shape::size(&out_shape)?;
    let reduction: Vec<_> = (0..LABELS).filter(|&i| dims[i] != 0 && !out_axes.contains(&i)).collect();

    // The earlier two-operand kernel handles all free axes and contracts every shared axis.
    if let [a, b] = operands {
        let unique = maps.iter().all(|m| m.iter().enumerate().all(|(i, x)| !m[..i].contains(x)));
        let fast = unique
            && (0..LABELS).all(|id| {
                let count = maps.iter().filter(|m| m.contains(&id)).count();
                count == 0 || (count == 1 && out_axes.contains(&id)) || (count == 2 && !out_axes.contains(&id))
            });
        if fast && expr.len() <= 128 {
            return crate::contraction::simple_einsum(&expr, a, b);
        }
    }
    let k = reduction.iter().try_fold(1_usize, |v, &i| v.checked_mul(dims[i]).ok_or(TensorError::Budget))?;
    let cost = operands.len() + maps.iter().map(Vec::len).sum::<usize>() + out_axes.len() + reduction.len();
    if n.checked_mul(k).and_then(|v| v.checked_mul(cost)).is_none_or(|v| v > GENERAL_WORK_LIMIT) {
        return Err(TensorError::Budget);
    }
    // Borrow contiguous operands when possible; copy only nonstandard layouts.
    let data: Vec<std::borrow::Cow<'_, [f64]>> = operands
        .iter()
        .map(|t| match t.contiguous_values() {
            Some(v) => std::borrow::Cow::Borrowed(v),
            None => std::borrow::Cow::Owned(t.values()),
        })
        .collect();
    let compute = |index| {
        let mut coords = [0_usize; LABELS];
        decode(index, &out_axes, &dims, &mut coords);
        let mut sum = 0.;
        for red in 0..k {
            decode(red, &reduction, &dims, &mut coords);
            let mut product = 1.;
            for (map, values) in maps.iter().zip(&data) {
                let offset = map.iter().fold(0_usize, |v, &id| v * dims[id] + coords[id]);
                product *= values[offset];
            }
            sum += product;
        }
        sum
    };
    let values: Vec<f64> = if n >= 1024 { (0..n).into_par_iter().map(compute).collect() } else { (0..n).map(compute).collect() };
    Tensor::from_values(&out_shape, values)
}

#[cfg(test)]
mod implicit_tests {
    use super::{einsum, einsum_many};
    use crate::Tensor;

    #[test]
    fn implicit_output_matches_explicit_and_sorts_ascii() {
        let a = Tensor::from_values(&[2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
        let b = Tensor::from_values(&[3, 2], vec![1., 2., 3., 4., 5., 6.]).unwrap();
        assert_eq!(einsum("ij,jk", &a, &b).unwrap().values(), einsum("ij,jk->ik", &a, &b).unwrap().values());
        assert_eq!(einsum_many("zA", &[&a]).unwrap().shape(), &[3, 2]);
        assert_eq!(einsum_many("ii", &[&Tensor::identity(3).unwrap()]).unwrap().values(), vec![3.]);
        assert!(einsum_many("...i", &[&a]).is_err());
    }
}
