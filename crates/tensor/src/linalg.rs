//! Dense real matrix operations backed by faer. Limits apply before decomposition.
use crate::{Result, Tensor, TensorError, shape};
use faer::linalg::solvers::{PartialPivLu, Qr, Solve, Svd};
use faer::{Mat, MatRef};

const MAX_FACTOR_WORK: usize = 100_000_000;

pub struct QrFactors {
    pub q: Tensor,
    pub r: Tensor,
}
/// Thin SVD: A = U diag(s) V^T.
pub struct SvdFactors {
    pub u: Tensor,
    pub s: Tensor,
    pub v: Tensor,
}

fn matrix(t: &Tensor) -> Result<Mat<f64>> {
    if t.rank() != 2 {
        return Err(TensorError::Mismatch);
    }
    let (m, n) = (t.shape()[0], t.shape()[1]);
    let values = t.data.values();
    Ok(Mat::from_fn(m, n, |i, j| values[i * n + j]))
}

fn tensor(m: MatRef<'_, f64>) -> Result<Tensor> {
    let dims = [m.nrows(), m.ncols()];
    let mut values = Vec::with_capacity(shape::size(&dims)?);
    for i in 0..dims[0] {
        for j in 0..dims[1] {
            values.push(m[(i, j)]);
        }
    }
    Tensor::from_values(&dims, values)
}

fn factor_budget(t: &Tensor) -> Result<()> {
    if t.rank() != 2 {
        return Err(TensorError::Mismatch);
    }
    let (m, n) = (t.shape()[0], t.shape()[1]);
    if m.checked_mul(n).and_then(|v| v.checked_mul(m.min(n))).is_none_or(|v| v > MAX_FACTOR_WORK) {
        return Err(TensorError::Budget);
    }
    Ok(())
}

fn square(t: &Tensor) -> Result<usize> {
    factor_budget(t)?;
    if t.shape()[0] != t.shape()[1] {
        return Err(TensorError::Mismatch);
    }
    Ok(t.shape()[0])
}

// At a zero relative cutoff, a positive singular value must not be dropped
// merely because its ratio to the largest underflows to zero.
fn retained_singular_value(value: f64, largest: f64, rtol: f64) -> bool {
    if rtol == 0. { value > 0. } else { value / largest > rtol }
}

impl Tensor {
    pub fn identity(n: usize) -> Result<Self> {
        let size = shape::size(&[n, n])?;
        let mut values = vec![0.; size];
        for i in 0..n {
            values[i * n + i] = 1.;
        }
        Self::from_values(&[n, n], values)
    }

    pub fn diagonal(&self) -> Result<Self> {
        if self.rank() != 2 {
            return Err(TensorError::Mismatch);
        }
        let n = self.shape()[0].min(self.shape()[1]);
        let values = (0..n).map(|i| self.get(&[i, i])).collect::<Result<Vec<_>>>()?;
        Self::from_values(&[n], values)
    }

    pub fn trace(&self) -> Result<f64> {
        if self.rank() != 2 || self.shape()[0] != self.shape()[1] {
            return Err(TensorError::Mismatch);
        }
        let n = self.shape()[0];
        let values = self.data.values();
        crate::tensor::compensated_sum((0..n).map(|i| values[i * n + i]))
    }

    /// Scale before squaring and round to the input scale only once. Repeated
    /// hypot at the original scale can lose every increment for subnormal lanes.
    pub fn frobenius_norm(&self) -> Result<f64> {
        let values = self.data.values();
        let scale = values.iter().map(|x| x.abs()).fold(0_f64, f64::max);
        if scale == 0. {
            return Ok(0.);
        }
        let squares = crate::tensor::compensated_sum(values.iter().map(|x| {
            let normalized = x / scale;
            normalized * normalized
        }))?;
        let n = scale * squares.sqrt();
        if n.is_finite() { Ok(n) } else { Err(TensorError::NonFinite) }
    }

    pub fn determinant(&self) -> Result<f64> {
        square(self)?;
        let d = matrix(self)?.as_ref().determinant();
        if d.is_finite() { Ok(d) } else { Err(TensorError::NonFinite) }
    }

    /// Solve AX=B with partial-pivot LU. A zero pivot is singular; a nonfinite
    /// factor/result is an error. Use reciprocal_condition_2 for conditioning.
    /// A finite solution does not guarantee forward accuracy.
    pub fn solve(&self, rhs: &Tensor) -> Result<Self> {
        let n = square(self)?;
        let cols = match rhs.shape() {
            [r] if *r == n => 1,
            [r, c] if *r == n => *c,
            _ => return Err(TensorError::Mismatch),
        };
        if n.checked_mul(n).and_then(|v| v.checked_mul(cols)).is_none_or(|v| v > MAX_FACTOR_WORK) {
            return Err(TensorError::Budget);
        }
        let a = matrix(self)?;
        let rv = rhs.data.values();
        let b = Mat::from_fn(n, cols, |i, j| rv[i * cols + j]);
        let lu = PartialPivLu::new(a.as_ref());
        let u = lu.U();
        if (0..n).any(|i| (i..n).any(|j| !u[(i, j)].is_finite())) {
            return Err(TensorError::NonFinite);
        }
        if (0..n).any(|i| u[(i, i)] == 0.) {
            return Err(TensorError::Singular);
        }
        let x = lu.solve(b.as_ref());
        tensor(x.as_ref())?.reshape(rhs.shape())
    }

    pub fn inverse(&self) -> Result<Self> {
        let n = square(self)?;
        self.solve(&Self::identity(n)?)
    }

    pub fn qr(&self) -> Result<QrFactors> {
        factor_budget(self)?;
        let a = matrix(self)?;
        let qr = Qr::new(a.as_ref());
        Ok(QrFactors { q: tensor(qr.compute_thin_Q().as_ref())?, r: tensor(qr.thin_R())? })
    }

    pub fn svd(&self) -> Result<SvdFactors> {
        factor_budget(self)?;
        let a = matrix(self)?;
        let svd = Svd::new_thin(a.as_ref()).map_err(|_| TensorError::Convergence)?;
        let s = svd.S().column_vector();
        let n = self.shape()[0].min(self.shape()[1]);
        let values = (0..n).map(|i| s[i]).collect();
        Ok(SvdFactors { u: tensor(svd.U())?, s: Self::from_values(&[n], values)?, v: tensor(svd.V())? })
    }

    /// Lower-triangular factor L of an exactly symmetric positive-definite matrix.
    /// No symmetrization or diagonal regularization is performed implicitly.
    pub fn cholesky(&self) -> Result<Self> {
        let n = square(self)?;
        let values = self.data.values();
        for i in 0..n {
            for j in 0..i {
                if values[i * n + j] != values[j * n + i] {
                    return Err(TensorError::Mismatch);
                }
            }
        }
        let mut l = vec![0_f64; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut x = values[i * n + j];
                for k in 0..j {
                    x -= l[i * n + k] * l[j * n + k];
                }
                if !x.is_finite() {
                    return Err(TensorError::NonFinite);
                }
                if i == j && x <= 0. {
                    return Err(TensorError::Shape("matrix is not positive definite".into()));
                }
                let entry = if i == j { x.sqrt() } else { x / l[j * n + j] };
                if !entry.is_finite() {
                    return Err(TensorError::NonFinite);
                }
                l[i * n + j] = entry;
            }
        }
        Self::from_values(&[n, n], l)
    }

    /// Truncated-SVD Moore-Penrose pseudoinverse, with an explicit relative cutoff.
    /// Singular values at or below rtol times the largest are treated as zero.
    pub fn pseudoinverse(&self, rtol: f64) -> Result<Self> {
        if !rtol.is_finite() || !(0. ..=1.).contains(&rtol) {
            return Err(TensorError::NonFinite);
        }
        factor_budget(self)?;
        let factors = self.svd()?;
        let (m, n) = (self.shape()[0], self.shape()[1]);
        let k = m.min(n);
        let largest = factors.s.max();
        let s = factors.s.data.values();
        let u = factors.u.data.values();
        let v = factors.v.data.values();
        let mut out = vec![0_f64; shape::size(&[n, m])?];
        if largest != 0. {
            for i in 0..n {
                for j in 0..m {
                    out[i * m + j] = crate::tensor::compensated_sum(
                        (0..k).filter(|&p| retained_singular_value(s[p], largest, rtol)).map(|p| (v[i * k + p] * u[j * k + p]) / s[p]),
                    )?;
                }
            }
        }
        Self::from_values(&[n, m], out)
    }

    /// Compute singular values without materializing U and V as TensorBuffers.
    /// The backend's thin factorization still allocates its own factors.
    pub fn singular_values(&self) -> Result<Self> {
        factor_budget(self)?;
        let a = matrix(self)?;
        let svd = Svd::new_thin(a.as_ref()).map_err(|_| TensorError::Convergence)?;
        let s = svd.S().column_vector();
        let n = self.shape()[0].min(self.shape()[1]);
        Self::from_values(&[n], (0..n).map(|i| s[i]).collect())
    }

    /// Reciprocal spectral condition number (smallest / largest singular value).
    /// Zero means singular or below Float64 resolution. Values close to zero
    /// indicate sensitivity, even when LU returns a finite solution.
    pub fn reciprocal_condition_2(&self) -> Result<f64> {
        let s = self.singular_values()?;
        let max = s.max();
        if max == 0. {
            return Ok(0.);
        }
        Ok((s.min() / max).clamp(0., 1.))
    }

    /// Numerical matrix rank using an explicit relative singular-value tolerance.
    pub fn matrix_rank(&self, rtol: f64) -> Result<usize> {
        if !rtol.is_finite() || !(0. ..=1.).contains(&rtol) {
            return Err(TensorError::NonFinite);
        }
        let s = self.singular_values()?;
        let max = s.max();
        if max == 0. {
            return Ok(0);
        }
        Ok(s.data.values().iter().filter(|&&x| retained_singular_value(x, max, rtol)).count())
    }
}

#[cfg(test)]
mod tests {
    use super::retained_singular_value;

    #[test]
    fn zero_cutoff_keeps_positive_singular_values_even_if_ratio_underflows() {
        assert!(retained_singular_value(f64::from_bits(1), f64::MAX, 0.));
        assert!(!retained_singular_value(0., f64::MAX, 0.));
        assert!(!retained_singular_value(f64::from_bits(1), f64::MAX, 1e-15));
        assert!(!retained_singular_value(1., 2., 0.5));
    }
}
