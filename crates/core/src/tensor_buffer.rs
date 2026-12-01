//! Backend-independent immutable dense Float64 payload for workbook-owned tensor storage.
use crate::CellError;

pub const MAX_TENSOR_ELEMENTS: usize = 8 * 1024 * 1024;
pub const MAX_TENSOR_RANK: usize = 16;
pub const TENSOR_REFERENCE_PREFIX: &str = "AXT2|";

#[derive(Debug)]
pub struct TensorBuffer {
    shape: Vec<usize>,
    values: Vec<f64>,
}
impl TensorBuffer {
    pub fn new(shape: Vec<usize>, values: Vec<f64>) -> Result<Self, CellError> {
        if Self::element_count(&shape)? != values.len() {return Err(CellError::Value);}
        if values.iter().any(|x| !x.is_finite()) {return Err(CellError::Num);}
        Ok(Self {shape,values})
    }
    pub fn element_count(shape:&[usize])->Result<usize,CellError>{
        if shape.len()>MAX_TENSOR_RANK || shape.contains(&0){return Err(CellError::Value);}
        shape.iter().try_fold(1_usize,|n,&d|n.checked_mul(d).filter(|&v|v<=MAX_TENSOR_ELEMENTS).ok_or(CellError::Num))
    }
    pub fn shape(&self)->&[usize]{&self.shape}
    pub fn values(&self)->&[f64]{&self.values}
    pub fn len(&self)->usize{self.values.len()}
    pub fn is_empty(&self)->bool{self.values.is_empty()}
}
