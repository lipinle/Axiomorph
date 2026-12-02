//! Additional eager transformations and elementwise operations.
use crate::{Result, Tensor, TensorError, shape};
use ndarray::{Axis, Slice, concatenate, stack};
use rayon::prelude::*;

#[derive(Debug, Clone, Copy)]
pub enum UnaryOp {
    Negate,
    Abs,
    Square,
    Sqrt,
    Exp,
    Ln,
    Sin,
    Cos,
    Tan,
    Floor,
    Ceil,
    Round,
}

impl UnaryOp {
    fn apply(self, x: f64) -> f64 {
        match self {
            Self::Negate => -x,
            Self::Abs => x.abs(),
            Self::Square => x * x,
            Self::Sqrt => x.sqrt(),
            Self::Exp => x.exp(),
            Self::Ln => x.ln(),
            Self::Sin => x.sin(),
            Self::Cos => x.cos(),
            Self::Tan => x.tan(),
            Self::Floor => x.floor(),
            Self::Ceil => x.ceil(),
            Self::Round => x.round(),
        }
    }
}

impl Tensor {
    pub fn full(dims: &[usize], value: f64) -> Result<Self> {
        let n = shape::size(dims)?;
        if !value.is_finite() {
            return Err(TensorError::NonFinite);
        }
        Self::from_values(dims, vec![value; n])
    }

    pub fn ones(dims: &[usize]) -> Result<Self> {
        Self::full(dims, 1.)
    }

    pub fn unary(&self, op: UnaryOp) -> Result<Self> {
        let mut values = self.values();
        if values.len() >= 32_768 {
            values.par_iter_mut().for_each(|x| *x = op.apply(*x));
        } else {
            values.iter_mut().for_each(|x| *x = op.apply(*x));
        }
        Self::from_values(self.shape(), values)
    }

    /// Half-open positive-stride slice; rejects empty ranges and zero strides.
    pub fn slice_step(&self, axis: usize, start: usize, end: usize, step: usize) -> Result<Self> {
        if axis >= self.rank() || start >= end || end > self.shape()[axis] || step == 0 || step > isize::MAX as usize {
            return Err(TensorError::Index);
        }
        let source = self.view()?;
        // A stride at least as large as the interval selects only its first
        // item. Limit the equivalent stride before ndarray multiplies strides.
        let step = step.min(end - start);
        let view = source.slice_axis(Axis(axis), Slice::new(start as isize, Some(end as isize), step as isize));
        Self::from_values(view.shape(), view.iter().copied().collect())
    }

    /// Select one index and remove the corresponding dimension.
    pub fn select(&self, axis: usize, index: usize) -> Result<Self> {
        if axis >= self.rank() || index >= self.shape()[axis] {
            return Err(TensorError::Index);
        }
        let source = self.view()?;
        let view = source.index_axis(Axis(axis), index);
        Self::from_values(view.shape(), view.iter().copied().collect())
    }

    pub fn expand_dims(&self, axis: usize) -> Result<Self> {
        if axis > self.rank() {
            return Err(TensorError::Index);
        }
        let mut dims = self.shape().to_vec();
        dims.insert(axis, 1);
        self.reshape(&dims)
    }

    pub fn squeeze(&self, axis: usize) -> Result<Self> {
        if axis >= self.rank() || self.shape()[axis] != 1 {
            return Err(TensorError::Index);
        }
        let mut dims = self.shape().to_vec();
        dims.remove(axis);
        self.reshape(&dims)
    }

    pub fn flatten(&self) -> Result<Self> {
        self.reshape(&[self.len()])
    }

    /// Reverse axis order, following NumPy's default transpose convention.
    pub fn transpose(&self) -> Result<Self> {
        self.permute(&(0..self.rank()).rev().collect::<Vec<_>>())
    }

    /// Join tensors along an existing axis. Validate output size before allocating.
    pub fn concatenate(axis: usize, tensors: &[Self]) -> Result<Self> {
        let first = tensors.first().ok_or(TensorError::Mismatch)?;
        if axis >= first.rank() {
            return Err(TensorError::Index);
        }
        let mut dims = first.shape().to_vec();
        dims[axis] = 0;
        for t in tensors {
            if t.rank() != first.rank() || t.shape().iter().enumerate().any(|(i, &n)| i != axis && n != first.shape()[i]) {
                return Err(TensorError::Mismatch);
            }
            dims[axis] = dims[axis].checked_add(t.shape()[axis]).ok_or(TensorError::Budget)?;
        }
        shape::size(&dims)?;
        let views: Vec<_> = tensors.iter().map(Self::view).collect::<Result<_>>()?;
        Self::checked(concatenate(Axis(axis), &views).map_err(|_| TensorError::Mismatch)?)
    }

    /// Join equally shaped tensors along a new axis.
    pub fn stack(axis: usize, tensors: &[Self]) -> Result<Self> {
        let first = tensors.first().ok_or(TensorError::Mismatch)?;
        if axis > first.rank() {
            return Err(TensorError::Index);
        }
        if tensors.iter().any(|t| t.shape() != first.shape()) {
            return Err(TensorError::Mismatch);
        }
        let mut dims = first.shape().to_vec();
        dims.insert(axis, tensors.len());
        shape::size(&dims)?;
        let views: Vec<_> = tensors.iter().map(Self::view).collect::<Result<_>>()?;
        Self::checked(stack(Axis(axis), &views).map_err(|_| TensorError::Mismatch)?)
    }

    /// Compensated mean with an overflow-safe scaled fallback.
    pub fn mean_axis(&self, axis: usize) -> Result<Self> {
        if axis >= self.rank() {
            return Err(TensorError::Index);
        }
        let n = self.shape()[axis];
        let result = self.view()?.map_axis(Axis(axis), |lane| crate::tensor::finite_mean(|| lane.iter().copied(), n).unwrap_or(f64::NAN));
        Self::checked(result)
    }

    pub fn min(&self) -> f64 {
        self.data.values().iter().copied().fold(f64::INFINITY, f64::min)
    }
    pub fn max(&self) -> f64 {
        self.data.values().iter().copied().fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn min_axis(&self, axis: usize) -> Result<Self> {
        if axis >= self.rank() {
            return Err(TensorError::Index);
        }
        Self::checked(self.view()?.map_axis(Axis(axis), |lane| lane.iter().copied().fold(f64::INFINITY, f64::min)))
    }

    pub fn max_axis(&self, axis: usize) -> Result<Self> {
        if axis >= self.rank() {
            return Err(TensorError::Index);
        }
        Self::checked(self.view()?.map_axis(Axis(axis), |lane| lane.iter().copied().fold(f64::NEG_INFINITY, f64::max)))
    }

    /// A read-only borrowed view for callers that can operate without copying.
    pub fn view(&self) -> Result<ndarray::ArrayViewD<'_, f64>> {
        // TensorBuffer validates rank, dimensions, element count and contiguous row-major layout.
        ndarray::ArrayViewD::from_shape(ndarray::IxDyn(self.shape()), self.data.values()).map_err(|_| TensorError::Mismatch)
    }

    /// Read a logical contiguous row-major interval when an array has standard layout.
    pub fn contiguous_values(&self) -> Option<&[f64]> {
        Some(self.data.values())
    }

    /// Build a tensor by gathering coordinates in the supplied order.
    /// Unlike slicing this returns a rank-one tensor.
    pub fn gather(&self, indices: &[Vec<usize>]) -> Result<Self> {
        shape::size(&[indices.len()])?;
        let values = indices.iter().map(|index| self.get(index)).collect::<Result<Vec<_>>>()?;
        Self::from_values(&[indices.len()], values)
    }

    /// Check a broadcast without allocating the result.
    pub fn broadcast_shape(&self, other: &Self) -> Result<Vec<usize>> {
        shape::broadcast_shape(self.shape(), other.shape())
    }
}
