//! Backend-independent immutable dense Float64 payload for workbook-owned tensor storage.
use crate::CellError;
use sha2::{Digest, Sha256};
use std::sync::{Arc, OnceLock};

pub const MAX_TENSOR_ELEMENTS: usize = 8 * 1024 * 1024;
pub const MAX_TENSOR_RANK: usize = 16;
pub const TENSOR_REFERENCE_PREFIX: &str = "AXT2|";

#[derive(Debug)]
pub struct TensorBuffer {
    shape: Vec<usize>,
    values: Arc<Vec<f64>>,
    key: OnceLock<String>,
}
impl TensorBuffer {
    pub fn new(shape: Vec<usize>, values: Vec<f64>) -> Result<Self, CellError> {
        if Self::element_count(&shape)? != values.len() {
            return Err(CellError::Value);
        }
        if values.iter().any(|x| !x.is_finite()) {
            return Err(CellError::Num);
        }
        Ok(Self { shape, values: Arc::new(values), key: OnceLock::new() })
    }
    pub fn element_count(shape: &[usize]) -> Result<usize, CellError> {
        if shape.len() > MAX_TENSOR_RANK || shape.contains(&0) {
            return Err(CellError::Value);
        }
        shape.iter().try_fold(1_usize, |n, &d| n.checked_mul(d).filter(|&v| v <= MAX_TENSOR_ELEMENTS).ok_or(CellError::Num))
    }
    pub fn shape(&self) -> &[usize] {
        &self.shape
    }
    pub fn values(&self) -> &[f64] {
        self.values.as_slice()
    }
    pub fn len(&self) -> usize {
        self.values.len()
    }
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }
    /// Shape-only transformation shares the existing immutable allocation.
    pub fn reshape(&self, shape: Vec<usize>) -> Result<Self, CellError> {
        if Self::element_count(&shape)? != self.len() {
            return Err(CellError::Value);
        }
        Ok(Self { shape, values: self.values.clone(), key: OnceLock::new() })
    }
    pub fn shares_values(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.values, &other.values)
    }
    /// Same AXT2 digest as the previous workbook store; cached once per immutable shape/payload.
    pub fn content_key(&self) -> &str {
        self.key
            .get_or_init(|| {
                let mut h = Sha256::new();
                h.update(b"Axiomorph tensor f64 row-major v2");
                h.update((self.shape.len() as u64).to_le_bytes());
                for &d in &self.shape {
                    h.update((d as u64).to_le_bytes());
                }
                let mut buf = [0_u8; 8192];
                for chunk in self.values().chunks(1024) {
                    for (x, out) in chunk.iter().zip(buf.as_chunks_mut::<8>().0) {
                        out.copy_from_slice(&x.to_bits().to_le_bytes());
                    }
                    h.update(&buf[..chunk.len() * 8]);
                }
                let mut key = String::from(TENSOR_REFERENCE_PREFIX);
                use std::fmt::Write;
                for b in h.finalize() {
                    let _ = write!(&mut key, "{b:02x}");
                }
                key
            })
            .as_str()
    }
}
