use crate::{Result, TensorError, shape};
use gridcraft_core::TensorBuffer;
use ndarray::{ArrayD, Axis, IxDyn, Slice, Zip};
use rayon::prelude::*;
use std::sync::Arc;

const PAR_THRESHOLD: usize = 32_768;

// Neumaier compensated summation in logical order, including the case where
// the next term is larger in magnitude than the running sum. Intermediate
// overflow remains an error rather than silently publishing a nonfinite value.
pub(crate) fn compensated_sum(values: impl Iterator<Item = f64>) -> Result<f64> {
    let mut sum = 0_f64;
    let mut correction = 0_f64;
    for x in values {
        let next = sum + x;
        correction += if sum.abs() >= x.abs() { (sum - next) + x } else { (x - next) + sum };
        sum = next;
    }
    let result = sum + correction;
    if result.is_finite() { Ok(result) } else { Err(TensorError::NonFinite) }
}

// First sum without scaling: dividing every subnormal term by the length can
// lose all its bits. If the unscaled sum overflows, normalize by the largest
// magnitude and retry. Every caller supplies a nonempty validated finite lane.
pub(crate) fn finite_mean<I: Iterator<Item = f64>>(values: impl Fn() -> I, len: usize) -> Result<f64> {
    let n = len as f64;
    if let Ok(sum) = compensated_sum(values()) {
        return Ok(sum / n);
    }
    let scale = values().map(f64::abs).fold(0_f64, f64::max);
    if scale == 0. {
        return Ok(0.);
    }
    let normalized = compensated_sum(values().map(|x| x / scale))? / n;
    // A mean of values in [-scale, scale] must lie within the same interval.
    // The clamp only handles rounding at this known mathematical boundary.
    Ok(normalized.clamp(-1., 1.) * scale)
}

#[derive(Debug, Clone, Copy)]
pub enum BinaryOp {
    Add,
    Subtract,
    Multiply,
    Divide,
    Power,
    Minimum,
    Maximum,
}

impl BinaryOp {
    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Self::Add => a + b,
            Self::Subtract => a - b,
            Self::Multiply => a * b,
            Self::Divide => a / b,
            Self::Power => a.powf(b),
            Self::Minimum => a.min(b),
            Self::Maximum => a.max(b),
        }
    }
}

/// Immutable shared storage. Cloning a tensor is cheap; operations return new tensors.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub(crate) data: Arc<TensorBuffer>,
}

impl Tensor {
    pub fn from_values(dims: &[usize], values: Vec<f64>) -> Result<Self> {
        if shape::size(dims)? != values.len() {
            return Err(TensorError::Mismatch);
        }
        let buffer = TensorBuffer::new(dims.to_vec(), values).map_err(|_| TensorError::NonFinite)?;
        Ok(Self::from_buffer(Arc::new(buffer)))
    }

    /// The workbook and numerical engine share the same validated, immutable row-major data.
    pub fn from_buffer(data: Arc<TensorBuffer>) -> Self {
        Self { data }
    }
    pub fn buffer(&self) -> Arc<TensorBuffer> {
        self.data.clone()
    }

    pub(crate) fn checked(data: ArrayD<f64>) -> Result<Self> {
        let dims = data.shape().to_vec();
        let n = shape::size(&dims)?;
        let values = if data.is_standard_layout() {
            let (mut raw, offset) = data.into_raw_vec_and_offset();
            let start = offset.ok_or(TensorError::Mismatch)?;
            let end = start.checked_add(n).ok_or(TensorError::Budget)?;
            if end > raw.len() {
                return Err(TensorError::Mismatch);
            }
            if start != 0 {
                raw.copy_within(start..end, 0);
            }
            raw.truncate(n);
            raw
        } else {
            data.iter().copied().collect()
        };
        Self::from_values(&dims, values)
    }

    pub fn scalar(value: f64) -> Result<Self> {
        Self::from_values(&[], vec![value])
    }

    pub fn zeros(dims: &[usize]) -> Result<Self> {
        let n = shape::size(dims)?;
        Self::from_values(dims, vec![0.0; n])
    }

    pub fn shape(&self) -> &[usize] {
        self.data.shape()
    }
    pub fn rank(&self) -> usize {
        self.data.shape().len()
    }
    pub fn len(&self) -> usize {
        self.data.len()
    }
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Logical row-major order, including after permutation.
    pub fn values(&self) -> Vec<f64> {
        self.data.values().to_vec()
    }

    pub fn get(&self, index: &[usize]) -> Result<f64> {
        if index.len() != self.rank() {
            return Err(TensorError::Index);
        }
        self.view()?.get(IxDyn(index)).copied().ok_or(TensorError::Index)
    }

    pub fn reshape(&self, dims: &[usize]) -> Result<Self> {
        if shape::size(dims)? != self.len() {
            return Err(TensorError::Mismatch);
        }
        if dims == self.shape() {
            return Ok(self.clone());
        }
        Ok(Self::from_buffer(Arc::new(self.data.reshape(dims.to_vec()).map_err(|_| TensorError::Mismatch)?)))
    }

    pub fn permute(&self, order: &[usize]) -> Result<Self> {
        if order.len() != self.rank() {
            return Err(TensorError::Index);
        }
        shape::axes(self.rank(), order)?;
        let view = self.view()?.permuted_axes(IxDyn(order));
        Self::from_values(view.shape(), view.iter().copied().collect())
    }

    /// Nonempty half-open interval with unit stride. Other axes are unchanged.
    pub fn slice(&self, axis: usize, start: usize, end: usize) -> Result<Self> {
        if axis >= self.rank() || start >= end || end > self.shape()[axis] {
            return Err(TensorError::Index);
        }
        let source = self.view()?;
        let view = source.slice_axis(Axis(axis), Slice::from(start..end));
        Self::from_values(view.shape(), view.iter().copied().collect())
    }

    pub fn broadcast_to(&self, dims: &[usize]) -> Result<Self> {
        shape::size(dims)?;
        if dims == self.shape() {
            return Ok(self.clone());
        }
        let source = self.view()?;
        let view = source.broadcast(IxDyn(dims)).ok_or(TensorError::Mismatch)?;
        Self::from_values(dims, view.iter().copied().collect())
    }

    pub fn binary(&self, other: &Self, op: BinaryOp) -> Result<Self> {
        let dims = shape::broadcast_shape(self.shape(), other.shape())?;
        let n = shape::size(&dims)?;
        let av = self.view()?;
        let bv = other.view()?;
        let a = av.broadcast(IxDyn(&dims)).ok_or(TensorError::Mismatch)?;
        let b = bv.broadcast(IxDyn(&dims)).ok_or(TensorError::Mismatch)?;
        let zip = Zip::from(a).and(b);
        let result = if n >= PAR_THRESHOLD { zip.par_map_collect(|&x, &y| op.apply(x, y)) } else { zip.map_collect(|&x, &y| op.apply(x, y)) };
        Self::checked(result)
    }

    pub fn scale(&self, factor: f64) -> Result<Self> {
        if !factor.is_finite() {
            return Err(TensorError::NonFinite);
        }
        let mut values = self.values();
        if values.len() >= PAR_THRESHOLD {
            values.par_iter_mut().for_each(|x| *x *= factor);
        } else {
            values.iter_mut().for_each(|x| *x *= factor);
        }
        Self::from_values(self.shape(), values)
    }

    /// Fixed logical order; overflow or NaN is reported, never silently substituted.
    pub fn sum(&self) -> Result<f64> {
        compensated_sum(self.data.values().iter().copied())
    }

    pub fn sum_axis(&self, axis: usize) -> Result<Self> {
        if axis >= self.rank() {
            return Err(TensorError::Index);
        }
        Self::checked(self.view()?.map_axis(Axis(axis), |lane| compensated_sum(lane.iter().copied()).unwrap_or(f64::NAN)))
    }

    pub fn mean(&self) -> Result<f64> {
        finite_mean(|| self.data.values().iter().copied(), self.len())
    }

    pub fn matmul(&self, other: &Self) -> Result<Self> {
        if self.rank() != 2 || other.rank() != 2 {
            return Err(TensorError::Mismatch);
        }
        self.contract(other, &[1], &[0])
    }

    /// General contraction; free left axes followed by free right axes.
    pub fn contract(&self, other: &Self, left: &[usize], right: &[usize]) -> Result<Self> {
        crate::contraction::contract(self, other, left, right)
    }
}
