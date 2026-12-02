//! Standalone release benchmark, no timing thresholds or external benchmarking dependency.
//! Run in fresh processes with RAYON_NUM_THREADS=1 and with the target CPU's thread count.
#[cfg(not(target_arch = "wasm32"))]
use axiomorph_tensor::{BinaryOp, Tensor, UnaryOp, einsum_many};
#[cfg(not(target_arch = "wasm32"))]
use gridcraft_core::TensorBuffer;
#[cfg(not(target_arch = "wasm32"))]
use std::sync::Arc;
#[cfg(not(target_arch = "wasm32"))]
use std::{
    hint::black_box,
    time::{Duration, Instant},
};

#[cfg(not(target_arch = "wasm32"))]
fn measure(mut action: impl FnMut(), label: &str, iterations: usize) {
    action();
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        // This benchmark is compiled and executed only on native targets.
        #[allow(clippy::disallowed_methods, reason = "native-only benchmark clock")]
        let start = Instant::now();
        action();
        samples.push(start.elapsed());
    }
    samples.sort_unstable();
    let median = samples[samples.len() / 2];
    let best = samples[0];
    let mean = samples.iter().sum::<Duration>() / iterations as u32;
    println!("{label},{iterations},{:.6},{:.6},{:.6}", median.as_secs_f64() * 1000., best.as_secs_f64() * 1000., mean.as_secs_f64() * 1000.);
}

#[cfg(not(target_arch = "wasm32"))]
fn main() {
    eprintln!("Rayon workers: {}", rayon::current_num_threads());
    println!("operation,iterations,median_ms,best_ms,mean_ms");
    for n in [4096_usize, 32768, 262144, 1048576, 8388608] {
        let data = Arc::new(TensorBuffer::new(vec![n], vec![2.; n]).unwrap());
        let t = Tensor::from_buffer(data.clone());
        let s = Tensor::scalar(3.).unwrap();
        let loops = if n > 1_048_576 { 5 } else { 15 };
        measure(
            || {
                black_box(Tensor::from_buffer(black_box(data.clone())));
            },
            &format!("shared_adapter_{n}"),
            1000,
        );
        measure(
            || {
                black_box(t.reshape(&[1, n]).unwrap());
            },
            &format!("reshape_{n}"),
            1000,
        );
        measure(
            || {
                black_box(t.binary(&s, BinaryOp::Add).unwrap());
            },
            &format!("broadcast_add_{n}"),
            loops,
        );
        measure(
            || {
                black_box(t.unary(UnaryOp::Square).unwrap());
            },
            &format!("unary_square_{n}"),
            loops,
        );
        measure(
            || {
                black_box(t.sum().unwrap());
            },
            &format!("sum_{n}"),
            loops,
        );
        measure(
            || {
                black_box(data.content_key());
            },
            &format!("cached_hash_{n}"),
            1000,
        );
        measure(
            || {
                let b = TensorBuffer::new(vec![n], vec![2.; n]).unwrap();
                black_box(b.content_key());
            },
            &format!("construct_and_hash_{n}"),
            loops,
        );
    }
    for n in [64_usize, 128, 256, 512] {
        let a = Tensor::full(&[n, n], 2.).unwrap();
        let b = Tensor::full(&[n, n], 3.).unwrap();
        measure(
            || {
                black_box(a.matmul(&b).unwrap());
            },
            &format!("matmul_{n}"),
            5,
        );
    }
    // Exercise the reordered-axis path and an explicit large temporary-payload case.
    let x = Tensor::ones(&[128, 16, 128]).unwrap();
    let y = Tensor::ones(&[128, 16, 128]).unwrap();
    measure(
        || {
            let z = x.contract(&y, &[0, 1], &[0, 1]).unwrap();
            assert_eq!(z.get(&[0, 0]).unwrap(), 2048.);
            black_box(z);
        },
        "permuted_contract_128x16x128",
        3,
    );
    drop(x);
    drop(y);
    let x = Tensor::ones(&[2048, 16]).unwrap();
    let y = Tensor::ones(&[16, 2048]).unwrap();
    measure(
        || {
            let z = x.matmul(&y).unwrap();
            assert_eq!(z.get(&[2047, 2047]).unwrap(), 16.);
            black_box(z);
        },
        "large_output_matmul_2048",
        3,
    );
    drop(x);
    drop(y);
    let a = Tensor::ones(&[8, 16, 16]).unwrap();
    let b = Tensor::ones(&[8, 16, 16]).unwrap();
    measure(
        || {
            black_box(einsum_many("bij,bjk->bik", &[&a, &b]).unwrap());
        },
        "batched_einsum_8x16x16",
        10,
    );
}

// Cargo may build all targets for wasm; never read a native clock there.
#[cfg(target_arch = "wasm32")]
fn main() {}
