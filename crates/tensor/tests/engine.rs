use axiomorph_tensor::{BinaryOp, MAX_ELEMENTS, Tensor, TensorError, einsum};

fn t(shape: &[usize], values: &[f64]) -> Tensor {
    Tensor::from_values(shape, values.to_vec()).expect("valid test tensor")
}

#[test]
fn scalar_and_shape() {
    let a = Tensor::scalar(2.0).unwrap();
    assert_eq!(a.rank(), 0);
    assert_eq!(a.get(&[]).unwrap(), 2.0);
    assert_eq!(a.broadcast_to(&[2, 2]).unwrap().values(), vec![2.0; 4]);
}

#[test]
fn shape_transformations() {
    let a = t(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    assert_eq!(a.permute(&[1, 0]).unwrap().values(), vec![1., 4., 2., 5., 3., 6.]);
    assert_eq!(a.slice(1, 1, 3).unwrap().values(), vec![2., 3., 5., 6.]);
    assert_eq!(a.reshape(&[3, 2]).unwrap().get(&[2, 1]).unwrap(), 6.);
    assert!(a.permute(&[0, 0]).is_err());
    assert!(a.slice(0, 0, 3).is_err());
    assert!(a.get(&[2, 0]).is_err());
}

#[test]
fn arithmetic_broadcast_and_reduction() {
    let a = t(&[2, 2], &[1., 2., 3., 4.]);
    let b = t(&[2], &[10., 20.]);
    assert_eq!(a.binary(&b, BinaryOp::Add).unwrap().values(), vec![11., 22., 13., 24.]);
    assert_eq!(a.sum_axis(0).unwrap().values(), vec![4., 6.]);
    assert_eq!(a.mean().unwrap(), 2.5);
    assert!(a.binary(&t(&[3], &[1., 2., 3.]), BinaryOp::Add).is_err());
    assert!(a.binary(&Tensor::scalar(0.).unwrap(), BinaryOp::Divide).is_err());
}

#[test]
fn parallel_elementwise_matches_expected() {
    let a = Tensor::from_values(&[65_536], vec![2.; 65_536]).unwrap();
    let b = Tensor::scalar(3.).unwrap();
    let c = a.binary(&b, BinaryOp::Multiply).unwrap().scale(2.).unwrap();
    assert_eq!(c.values(), vec![12.; 65_536]);
}

#[test]
fn matrix_contraction_and_einsum() {
    let a = t(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    let b = t(&[3, 2], &[7., 8., 9., 10., 11., 12.]);
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.shape(), &[2, 2]);
    assert_eq!(c.values(), vec![58., 64., 139., 154.]);
    assert_eq!(einsum("ij,jk->ki", &a, &b).unwrap().values(), vec![58., 139., 64., 154.]);
}

#[test]
fn rank_three_and_multiple_axis_contraction() {
    let a = t(&[2, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    let b = t(&[2, 2], &[1., 0., 0., 1.]);
    assert_eq!(einsum("ijk,kl->ijl", &a, &b).unwrap().values(), a.values());
    assert_eq!(a.contract(&b, &[2, 1], &[0, 1]).unwrap().values(), vec![5., 13.]);
    assert!(a.contract(&b, &[0, 0], &[0, 1]).is_err());
}

#[test]
fn dot_outer_and_implicit_einsum() {
    let a = t(&[2], &[1., 2.]);
    let b = t(&[2], &[3., 4.]);
    assert_eq!(einsum("i,i->", &a, &b).unwrap().get(&[]).unwrap(), 11.);
    assert_eq!(einsum("i,j->ji", &a, &b).unwrap().values(), vec![3., 6., 4., 8.]);
    assert_eq!(einsum("i,i->i", &a, &b).unwrap().values(), vec![3., 8.]);
    assert_eq!(einsum("i,j", &a, &b).unwrap().values(), vec![3., 4., 6., 8.]);
    assert!(einsum("...i,j", &a, &b).is_err());
}

#[test]
fn bounded_and_finite() {
    assert!(matches!(Tensor::zeros(&[MAX_ELEMENTS, 2]), Err(TensorError::Budget)));
    assert!(matches!(Tensor::zeros(&[usize::MAX, 2]), Err(TensorError::Budget)));
    assert!(Tensor::zeros(&[0]).is_err());
    assert!(Tensor::scalar(f64::NAN).is_err());
    assert!(Tensor::scalar(f64::MAX).unwrap().scale(2.).is_err());
    let a = Tensor::zeros(&[1024, 1024]).unwrap();
    assert!(matches!(a.matmul(&a), Err(TensorError::Budget)));
}
