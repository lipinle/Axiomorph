use axiomorph_tensor::{BinaryOp, Tensor};
use gridcraft_core::TensorBuffer;
use std::sync::Arc;

#[test]
fn workbook_adapter_and_reshape_share_allocation() {
    let raw = Arc::new(TensorBuffer::new(vec![128, 128, 8], vec![2.; 131_072]).unwrap());
    let t = Tensor::from_buffer(raw.clone());
    assert!(Arc::ptr_eq(&raw, &t.buffer()));
    assert_eq!(t.view().unwrap().as_ptr(), raw.values().as_ptr());
    let flat = t.reshape(&[131_072]).unwrap();
    assert!(raw.shares_values(&flat.buffer()));
    assert_eq!(flat.get(&[131_071]).unwrap(), 2.);
    assert_ne!(raw.content_key(), flat.buffer().content_key());
    assert_eq!(raw.content_key(), t.buffer().content_key());
    let out = t.binary(&Tensor::scalar(3.).unwrap(), BinaryOp::Add).unwrap();
    assert!(!raw.shares_values(&out.buffer()));
    assert_eq!(out.get(&[127, 127, 7]).unwrap(), 5.);
    assert_eq!(raw.values()[0], 2.);
}

#[test]
fn noncontiguous_transforms_normalize_in_logical_order() {
    let t = Tensor::from_values(&[2, 3], vec![1., 2., 3., 4., 5., 6.]).unwrap();
    let u = t.transpose().unwrap();
    assert_eq!(u.contiguous_values(), Some(&[1., 4., 2., 5., 3., 6.][..]));
    assert_eq!(u.reshape(&[6]).unwrap().values(), vec![1., 4., 2., 5., 3., 6.]);
    assert_eq!(t.matmul(&u).unwrap().values(), vec![14., 32., 32., 77.]);
    assert_eq!(u.matmul(&t).unwrap().values(), vec![17., 22., 27., 22., 29., 36., 27., 36., 45.]);
}

#[test]
fn cached_digest_is_stable_and_preserves_signed_zero() {
    let a = TensorBuffer::new(vec![1], vec![0.]).unwrap();
    let b = TensorBuffer::new(vec![1], vec![-0.]).unwrap();
    assert_ne!(a.content_key(), b.content_key());
    assert_eq!(a.content_key().as_ptr(), a.content_key().as_ptr());
}
