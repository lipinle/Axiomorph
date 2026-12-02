use axiomorph_tensor::{BinaryOp, MAX_ELEMENTS, MAX_RANK, Tensor, TensorError, UnaryOp};

fn t(dims: &[usize], v: &[f64]) -> Tensor {
    Tensor::from_values(dims, v.to_vec()).unwrap()
}

#[test]
fn constructors_and_unary_domains() {
    let a = Tensor::ones(&[2, 3]).unwrap();
    assert_eq!(a.values(), vec![1.; 6]);
    assert_eq!(a.unary(UnaryOp::Negate).unwrap().values(), vec![-1.; 6]);
    assert!(a.unary(UnaryOp::Negate).unwrap().unary(UnaryOp::Sqrt).is_err());
    assert!(Tensor::scalar(0.).unwrap().unary(UnaryOp::Ln).is_err());
    assert!(Tensor::full(&[1], f64::INFINITY).is_err());
    assert_eq!(t(&[2], &[4., 9.]).unary(UnaryOp::Sqrt).unwrap().values(), vec![2., 3.]);
}

#[test]
fn broadcast_arithmetic() {
    let a = t(&[2, 1, 2], &[1., 2., 3., 4.]);
    let b = t(&[3, 1], &[2., 3., 4.]);
    assert_eq!(a.broadcast_shape(&b).unwrap(), vec![2, 3, 2]);
    let c = a.binary(&b, BinaryOp::Power).unwrap();
    assert_eq!(c.shape(), &[2, 3, 2]);
    assert_eq!(c.values(), vec![1., 4., 1., 8., 1., 16., 9., 16., 27., 64., 81., 256.]);
    assert_eq!(a.binary(&Tensor::scalar(2.).unwrap(), BinaryOp::Minimum).unwrap().values(), vec![1., 2., 2., 2.]);
    assert!(Tensor::scalar(-1.).unwrap().binary(&Tensor::scalar(0.5).unwrap(), BinaryOp::Power).is_err());
}

#[test]
fn indexing_and_shape_operations() {
    let a = t(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    assert_eq!(a.slice_step(1, 0, 3, 2).unwrap().values(), vec![1., 3., 4., 6.]);
    assert_eq!(a.select(1, 1).unwrap().values(), vec![2., 5.]);
    assert_eq!(a.expand_dims(1).unwrap().shape(), &[2, 1, 3]);
    assert_eq!(a.expand_dims(1).unwrap().squeeze(1).unwrap().values(), a.values());
    assert_eq!(a.flatten().unwrap().shape(), &[6]);
    assert_eq!(a.transpose().unwrap().values(), vec![1., 4., 2., 5., 3., 6.]);
    assert_eq!(a.gather(&[vec![1, 2], vec![0, 0]]).unwrap().values(), vec![6., 1.]);
    assert_eq!(a.view().unwrap().shape(), &[2, 3]);
    assert_eq!(a.contiguous_values(), Some(&[1., 2., 3., 4., 5., 6.][..]));
    assert!(a.slice_step(0, 0, 2, 0).is_err());
    assert!(a.squeeze(0).is_err());
}

#[test]
fn joins_and_stack() {
    let a = t(&[2, 2], &[1., 2., 3., 4.]);
    let b = t(&[2, 1], &[5., 6.]);
    let c = Tensor::concatenate(1, &[a.clone(), b]).unwrap();
    assert_eq!(c.shape(), &[2, 3]);
    assert_eq!(c.values(), vec![1., 2., 5., 3., 4., 6.]);
    let s = Tensor::stack(1, &[a.clone(), a.clone()]).unwrap();
    assert_eq!(s.shape(), &[2, 2, 2]);
    assert_eq!(s.values(), vec![1., 2., 1., 2., 3., 4., 3., 4.]);
    assert!(Tensor::concatenate(0, &[]).is_err());
    assert!(Tensor::stack(0, &[a, Tensor::scalar(1.).unwrap()]).is_err());
}

#[test]
fn axis_reductions() {
    let a = t(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
    assert_eq!(a.min(), 1.);
    assert_eq!(a.max(), 6.);
    assert_eq!(a.min_axis(0).unwrap().values(), vec![1., 2., 3.]);
    assert_eq!(a.max_axis(1).unwrap().values(), vec![3., 6.]);
    assert_eq!(a.mean_axis(0).unwrap().values(), vec![2.5, 3.5, 4.5]);
    assert_eq!(t(&[2], &[f64::MAX, f64::MAX]).mean_axis(0).unwrap().get(&[]).unwrap(), f64::MAX);
    assert!(a.mean_axis(2).is_err());
}

#[test]
fn output_limits_before_allocation() {
    let a = Tensor::ones(&[4096, 1]).unwrap();
    let b = Tensor::ones(&[1, 4096]).unwrap();
    assert!(matches!(a.binary(&b, BinaryOp::Add), Err(TensorError::Budget)));
    let rank = Tensor::ones(&[1; MAX_RANK]).unwrap();
    assert!(matches!(rank.expand_dims(0), Err(TensorError::Budget)));
    assert!(matches!(Tensor::ones(&[MAX_ELEMENTS + 1]), Err(TensorError::Budget)));
}

#[test]
fn parallel_unary_does_not_change_input() {
    let a = Tensor::full(&[65_536], 3.).unwrap();
    let b = a.unary(UnaryOp::Square).unwrap();
    assert_eq!(b.values(), vec![9.; 65_536]);
    assert_eq!(a.get(&[0]).unwrap(), 3.);
}

#[test]
fn compensated_reductions_preserve_small_residuals() {
    let a = t(&[2, 3], &[1e16, 1., -1e16, -1e16, 2., 1e16]);
    assert_eq!(a.sum().unwrap(), 3.);
    assert_eq!(a.sum_axis(1).unwrap().values(), vec![1., 2.]);
    assert_eq!(a.mean().unwrap(), 0.5);
    assert_eq!(a.mean_axis(1).unwrap().values(), vec![1. / 3., 2. / 3.]);
    let diag = t(&[3, 3], &[1e16, 0., 0., 0., 1., 0., 0., 0., -1e16]);
    assert_eq!(diag.trace().unwrap(), 1.);
    assert_eq!(axiomorph_tensor::einsum_many("ii->", &[&diag]).unwrap().values(), vec![1.]);
}

#[test]
fn mean_preserves_subnormals_and_avoids_sum_overflow() {
    let tiny = f64::from_bits(1);
    let a = t(&[2, 2], &[tiny; 4]);
    assert_eq!(a.mean().unwrap().to_bits(), tiny.to_bits());
    assert_eq!(a.mean_axis(0).unwrap().values(), vec![tiny; 2]);
    let big = t(&[3], &[f64::MAX; 3]);
    assert!(matches!(big.sum(), Err(TensorError::NonFinite)));
    assert_eq!(big.mean().unwrap(), f64::MAX);
    assert_eq!(big.mean_axis(0).unwrap().values(), vec![f64::MAX]);
    let mixed = t(&[4], &[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX]);
    assert_eq!(mixed.mean().unwrap(), 0.);
}

#[test]
fn huge_positive_stride_is_equivalent_to_single_selection() {
    let a = t(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
    let sliced = a.slice_step(0, 1, 3, isize::MAX as usize).unwrap();
    assert_eq!(sliced.shape(), &[1, 2]);
    assert_eq!(sliced.values(), vec![3., 4.]);
}
