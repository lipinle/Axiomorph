//! Golden NPY/NPZ bytes generated with NumPy 2.3.5, not by the Rust codec.
use axiomorph_tensor::{Tensor, decode_npy, decode_npz, einsum_many};

fn fixture(s: &str) -> Vec<u8> {
    s.as_bytes().as_chunks::<2>().0.iter().map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap()).collect()
}
const A: &str = "934e554d5059010076007b276465736372273a20273c6638272c2027666f727472616e5f6f72646572273a2046616c73652c20277368617065273a2028322c2032292c207d202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020200a00000000000010400000000000001c4000000000000000400000000000001840";
const B: &str = "934e554d5059010076007b276465736372273a20273c6638272c2027666f727472616e5f6f72646572273a2046616c73652c20277368617065273a2028322c292c207d2020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020200a00000000000026400000000000002040";
const SOLVE: &str = "934e554d5059010076007b276465736372273a20273c6638272c2027666f727472616e5f6f72646572273a2046616c73652c20277368617065273a2028322c292c207d2020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020200a000000000000f03f000000000000f03f";
const SVD: &str = "934e554d5059010076007b276465736372273a20273c6638272c2027666f727472616e5f6f72646572273a2046616c73652c20277368617065273a2028322c292c207d2020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020200a361007d25e662440bd196e076b5fef3f";
const EINSUM: &str = "934e554d5059010076007b276465736372273a20273c6638272c2027666f727472616e5f6f72646572273a2046616c73652c20277368617065273a2028322c2032292c207d202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020202020200a0000000000003e40000000000080514000000000000034400000000000004940";
const NPZ: &str = "504b03042d000000080000002100d499ce24ffffffffffffffff05001400612e6e70790100100090000000000000004c000000000000009bec17ea1b10c9c850c650ad9e925a9c5ca46ea5a06e9366a1aea3a09e965f54529498179f5f94920a12774bcc294e058a17672416a402f91a463a9a3a0ab50a14002e0630f8600fa1191a00504b01022d032d000000080000002100d499ce244c00000090000000050000000000000000000000800100000000612e6e7079504b0506000000000100010033000000830000000000";

#[test]
fn fixture_headers_have_exact_numpy_lengths() {
    for (hex, length) in [(A, 160), (B, 144), (SOLVE, 144), (SVD, 144), (EINSUM, 160)] {
        let bytes = fixture(hex);
        assert_eq!(bytes.len(), length);
        assert_eq!(bytes[127], b'\n');
    }
    assert_eq!(fixture(NPZ).len(), 204);
}

fn compare(actual: &Tensor, expected: &Tensor) {
    assert_eq!(actual.shape(), expected.shape());
    for (x, y) in actual.values().into_iter().zip(expected.values()) {
        assert!((x - y).abs() <= 1e-10 * (1. + y.abs()), "{x} != {y}");
    }
}

#[test]
fn numpy_solve_svd_and_einsum_golden() {
    let a = decode_npy(&fixture(A)).unwrap();
    let b = decode_npy(&fixture(B)).unwrap();
    compare(&a.solve(&b).unwrap(), &decode_npy(&fixture(SOLVE)).unwrap());
    compare(&a.svd().unwrap().s, &decode_npy(&fixture(SVD)).unwrap());
    compare(&einsum_many("ij,jk", &[&a, &a]).unwrap(), &decode_npy(&fixture(EINSUM)).unwrap());
}

#[test]
fn numpy_compressed_npz_local_zip64_and_signed_zero() {
    let tensors = decode_npz(&fixture(NPZ)).unwrap();
    assert_eq!(tensors.len(), 1);
    assert_eq!(tensors[0].0, "a");
    assert_eq!(tensors[0].1.values()[0], 1.);
    assert_eq!(tensors[0].1.values()[1].to_bits(), (-0.0_f64).to_bits());
}

#[test]
fn parser_mutation_corpus_does_not_panic() {
    for seed in [fixture(A), fixture(NPZ)] {
        for end in 0..seed.len() {
            let _ = decode_npy(&seed[..end]);
            let _ = decode_npz(&seed[..end]);
        }
        for i in 0..seed.len() {
            for bit in [1, 0xff] {
                let mut input = seed.clone();
                input[i] ^= bit;
                let _ = decode_npy(&input);
                let _ = decode_npz(&input);
            }
        }
    }
}
