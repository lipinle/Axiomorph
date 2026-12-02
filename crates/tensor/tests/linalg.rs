use axiomorph_tensor::{Tensor, TensorError, einsum_many};

fn t(d: &[usize], v: &[f64]) -> Tensor {
    Tensor::from_values(d, v.to_vec()).unwrap()
}
fn close(a: &Tensor, b: &Tensor) {
    assert_eq!(a.shape(), b.shape());
    for (x, y) in a.values().into_iter().zip(b.values()) {
        assert!((x - y).abs() <= 1e-9 * (1. + y.abs()), "{x} != {y}");
    }
}

#[test]
fn solve_inverse_determinant() {
    let a = t(&[2, 2], &[4., 7., 2., 6.]);
    let b = t(&[2], &[11., 8.]);
    close(&a.solve(&b).unwrap(), &t(&[2], &[1., 1.]));
    close(&a.matmul(&a.inverse().unwrap()).unwrap(), &Tensor::identity(2).unwrap());
    assert!((a.determinant().unwrap() - 10.).abs() < 1e-9);
    assert_eq!(a.trace().unwrap(), 10.);
    assert!(matches!(t(&[2, 2], &[1., 2., 2., 4.]).inverse(), Err(TensorError::Singular)));
    assert!(a.solve(&t(&[3], &[1., 2., 3.])).is_err());
}

#[test]
fn qr_reconstruction() {
    let a = t(&[3, 2], &[1., 2., 3., 4., 5., 7.]);
    let qr = a.qr().unwrap();
    close(&qr.q.matmul(&qr.r).unwrap(), &a);
    close(&qr.q.transpose().unwrap().matmul(&qr.q).unwrap(), &Tensor::identity(2).unwrap());
}

#[test]
fn svd_reconstruction_and_rank() {
    let a = t(&[2, 3], &[1., 2., 3., 2., 4., 6.]);
    let svd = a.svd().unwrap();
    let diag = t(&[2, 2], &[svd.s.get(&[0]).unwrap(), 0., 0., svd.s.get(&[1]).unwrap()]);
    close(&svd.u.matmul(&diag).unwrap().matmul(&svd.v.transpose().unwrap()).unwrap(), &a);
    assert_eq!(a.matrix_rank(1e-10).unwrap(), 1);
    assert_eq!(Tensor::zeros(&[2, 3]).unwrap().matrix_rank(1e-10).unwrap(), 0);
}

#[test]
fn general_einsum_diagonal_reduction_and_many() {
    let a = t(&[2, 2], &[1., 2., 3., 4.]);
    let b = t(&[2], &[2., 3.]);
    assert_eq!(einsum_many("ii->i", &[&a]).unwrap().values(), vec![1., 4.]);
    assert_eq!(einsum_many("ii->", &[&a]).unwrap().values(), vec![5.]);
    assert_eq!(einsum_many("ij->i", &[&a]).unwrap().values(), vec![3., 7.]);
    assert_eq!(einsum_many("ij,j,j->i", &[&a, &b, &b]).unwrap().values(), vec![22., 48.]);
    assert_eq!(einsum_many("ij,ij->ij", &[&a, &a]).unwrap().values(), vec![1., 4., 9., 16.]);
    assert!(einsum_many("ij->ii", &[&a]).is_err());
    assert!(einsum_many("...i->i", &[&b]).is_err());
}

#[test]
fn batched_matmul_and_bounds() {
    let a = t(&[2, 2, 2], &[1., 2., 3., 4., 5., 6., 7., 8.]);
    let b = t(&[2, 2, 2], &[1., 0., 0., 1., 2., 0., 0., 2.]);
    assert_eq!(einsum_many("bij,bjk->bik", &[&a, &b]).unwrap().values(), vec![1., 2., 3., 4., 10., 12., 14., 16.]);
    let huge = Tensor::ones(&[512, 512]).unwrap();
    assert!(matches!(huge.qr(), Err(TensorError::Budget)));
    assert!(matches!(einsum_many("ij,jk,kl->il", &[&huge, &huge, &huge]), Err(TensorError::Budget)));
}

#[test]
fn stable_norm_and_shape_checks() {
    assert_eq!(t(&[2], &[3., 4.]).frobenius_norm().unwrap(), 5.);
    assert!(t(&[2], &[1., 2.]).qr().is_err());
    assert!(Tensor::zeros(&[2, 3]).unwrap().determinant().is_err());
}

#[test]
fn conditioning_is_not_confused_with_exact_singularity() {
    let a = t(&[2, 2], &[1e10, 0., 0., 1e-10]);
    let b = t(&[2], &[1e10, 1e-10]);
    close(&a.solve(&b).unwrap(), &t(&[2], &[1., 1.]));
    // Below Float64 relative resolution; a backend may round the tiny value to zero.
    assert!(a.reciprocal_condition_2().unwrap() <= 1e-18);
    let hilbert = Tensor::from_values(&[8, 8], (0..64).map(|i| 1. / (i / 8 + i % 8 + 1) as f64).collect()).unwrap();
    assert!(hilbert.reciprocal_condition_2().unwrap() < 1e-8);
    assert_eq!(Tensor::zeros(&[2, 2]).unwrap().reciprocal_condition_2().unwrap(), 0.);
}

#[test]
fn permuted_contraction_has_correct_order() {
    let a = t(&[2, 3, 2], &[1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 11., 12.]);
    let b = t(&[3, 2], &[1., 2., 3., 4., 5., 6.]);
    let out = a.contract(&b, &[1, 2], &[0, 1]).unwrap();
    assert_eq!(out.values(), vec![91., 217.]);
    let p = a.contract(&b, &[2, 1], &[1, 0]).unwrap();
    assert_eq!(p.values(), out.values());
}

#[test]
fn cholesky_reconstruction_and_domain() {
    let a = t(&[2, 2], &[4., 2., 2., 3.]);
    let l = a.cholesky().unwrap();
    close(&l, &t(&[2, 2], &[2., 0., 1., 2_f64.sqrt()]));
    close(&l.matmul(&l.transpose().unwrap()).unwrap(), &a);
    assert!(t(&[2, 2], &[1., 2., 0., 1.]).cholesky().is_err());
    assert!(t(&[2, 2], &[1., 2., 2., 1.]).cholesky().is_err());
    assert!(Tensor::zeros(&[2, 2]).unwrap().cholesky().is_err());
    assert!(Tensor::ones(&[512, 512]).unwrap().cholesky().is_err());
}

#[test]
fn pseudoinverse_rectangular_rank_deficient_and_cutoff() {
    let a = t(&[2, 3], &[1., 2., 3., 2., 4., 6.]);
    let p = a.pseudoinverse(1e-10).unwrap();
    assert_eq!(p.shape(), &[3, 2]);
    close(&a.matmul(&p).unwrap().matmul(&a).unwrap(), &a);
    close(&p.matmul(&a).unwrap().matmul(&p).unwrap(), &p);
    let ap = a.matmul(&p).unwrap();
    let pa = p.matmul(&a).unwrap();
    close(&ap, &ap.transpose().unwrap());
    close(&pa, &pa.transpose().unwrap());
    close(&Tensor::zeros(&[2, 3]).unwrap().pseudoinverse(1e-10).unwrap(), &Tensor::zeros(&[3, 2]).unwrap());
    close(&t(&[2, 2], &[2., 0., 0., 1e-12]).pseudoinverse(1e-6).unwrap(), &t(&[2, 2], &[0.5, 0., 0., 0.]));
    assert!(a.pseudoinverse(-1.).is_err());
    assert!(a.pseudoinverse(f64::NAN).is_err());
}

#[test]
fn norm_preserves_subnormal_increments_and_rejects_overflow() {
    let tiny = f64::from_bits(1);
    assert_eq!(Tensor::full(&[16], tiny).unwrap().frobenius_norm().unwrap().to_bits(), 4);
    assert_eq!(Tensor::full(&[16], -tiny).unwrap().frobenius_norm().unwrap().to_bits(), 4);
    let half = f64::MAX / 2.;
    let expected = half * 2_f64.sqrt();
    let actual = t(&[2], &[half, -half]).frobenius_norm().unwrap();
    assert!((actual / expected - 1.).abs() <= 4. * f64::EPSILON);
    assert_eq!(t(&[2], &[f64::MAX, f64::MAX]).frobenius_norm().unwrap_err(), TensorError::NonFinite);
    assert_eq!(t(&[2], &[-0., 0.]).frobenius_norm().unwrap().to_bits(), 0);
}

#[test]
fn rectangular_factors_and_independent_exact_solutions() {
    // A = u v^T, u=(1,2), v=(1,2,3); A^+ = v u^T / (5*14).
    let a = t(&[2, 3], &[1., 2., 3., 2., 4., 6.]);
    let expected = t(&[3, 2], &[1. / 70., 2. / 70., 2. / 70., 4. / 70., 3. / 70., 6. / 70.]);
    close(&a.pseudoinverse(1e-10).unwrap(), &expected);
    let wide = t(&[2, 3], &[1., 0., 2., 0., 3., 4.]);
    let qr = wide.qr().unwrap();
    close(&qr.q.matmul(&qr.r).unwrap(), &wide);
    close(&qr.q.transpose().unwrap().matmul(&qr.q).unwrap(), &Tensor::identity(2).unwrap());

    // Exact diagonal solve with two right-hand sides, including a small pivot.
    let diagonal = t(&[2, 2], &[8., 0., 0., 0.125]);
    let rhs = t(&[2, 2], &[16., -24., 0.5, 0.75]);
    let solution = diagonal.solve(&rhs).unwrap();
    close(&solution, &t(&[2, 2], &[2., -3., 4., 6.]));
    close(&diagonal.matmul(&solution).unwrap(), &rhs);
    assert!(diagonal.matrix_rank(f64::INFINITY).is_err());
    assert!(diagonal.matrix_rank(1.01).is_err());
}
