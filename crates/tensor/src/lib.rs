//! Dense immutable f64 tensors. Axis indices are zero-based; scalars have shape [].
//! No spreadsheet, GUI or file-system dependencies.
#![forbid(unsafe_code)]

mod contraction;
mod einsum;
mod linalg;
mod shape;
mod operations;
mod tensor;

pub use shape::{MAX_ELEMENTS, MAX_RANK, MAX_CONTRACTION_WORK};
pub use tensor::{BinaryOp, Tensor};
pub use operations::UnaryOp;
pub use einsum::{einsum, einsum_many};
pub use linalg::{SvdFactors, QrFactors};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TensorError {
    #[error("invalid shape: {0}")]
    Shape(String),
    #[error("invalid axis, index or slice")]
    Index,
    #[error("incompatible shapes or contraction dimensions")]
    Mismatch,
    #[error("tensor size or operation exceeds the configured budget")]
    Budget,
    #[error("non-finite input or result")]
    NonFinite,
    #[error("singular or numerically rank-deficient matrix")]
    Singular,
    #[error("numerical decomposition failed to converge")]
    Convergence,
    #[error("invalid or unsupported einsum expression: {0}")]
    Einsum(String),
}
pub type Result<T> = std::result::Result<T, TensorError>;
