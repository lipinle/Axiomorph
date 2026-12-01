use crate::{Result, TensorError};

pub const MAX_RANK: usize = gridcraft_core::MAX_TENSOR_RANK;
/// 64 MiB of f64 data per tensor; not a process-wide memory limit.
pub const MAX_ELEMENTS: usize = gridcraft_core::MAX_TENSOR_ELEMENTS;
/// Upper bound on the estimated scalar multiply-accumulates for one contraction.
pub const MAX_CONTRACTION_WORK: usize = 1_000_000_000;

pub(crate) fn size(shape: &[usize]) -> Result<usize> {
    if shape.len() > MAX_RANK {
        return Err(TensorError::Budget);
    }
    if shape.contains(&0) {
        return Err(TensorError::Shape("zero-length axes are not supported in the MVP".into()));
    }
    shape.iter().try_fold(1_usize, |n, &d| {
        n.checked_mul(d).filter(|&x| x <= MAX_ELEMENTS).ok_or(TensorError::Budget)
    })
}

pub(crate) fn axes(rank: usize, axes: &[usize]) -> Result<()> {
    let mut seen = [false; MAX_RANK];
    for &axis in axes {
        if axis >= rank || seen[axis] {
            return Err(TensorError::Index);
        }
        seen[axis] = true;
    }
    Ok(())
}

pub(crate) fn broadcast_shape(a: &[usize], b: &[usize]) -> Result<Vec<usize>> {
    let rank = a.len().max(b.len());
    let mut shape = vec![1; rank];
    for (i, out) in shape.iter_mut().rev().enumerate() {
        let x = a.iter().rev().nth(i).copied().unwrap_or(1);
        let y = b.iter().rev().nth(i).copied().unwrap_or(1);
        if x != y && x != 1 && y != 1 {
            return Err(TensorError::Mismatch);
        }
        *out = x.max(y);
    }
    size(&shape)?;
    Ok(shape)
}
