//! Dense immutable f64 tensors. Axis indices are zero-based; scalars have shape [].
//! No spreadsheet, GUI or file-system dependencies.
#![forbid(unsafe_code)]
#![cfg_attr(not(test), deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable))]

mod contraction;
mod einsum;
mod linalg;
mod npy;
mod operations;
mod shape;
mod tensor;

pub use einsum::{einsum, einsum_many};
pub use linalg::{QrFactors, SvdFactors};
pub use npy::{decode_npy, decode_npz, encode_npy, encode_npz};
pub use operations::UnaryOp;
pub use shape::{MAX_CONTRACTION_WORK, MAX_ELEMENTS, MAX_RANK};
pub use tensor::{BinaryOp, Tensor};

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
