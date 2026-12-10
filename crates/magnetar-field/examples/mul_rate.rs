//! The per-multiplication rate on this host (the hardware-normalization
//! constant for the paper comparison): VPCLMULQDQ GF(2^128) muls/s.

use magnetar_field::{mul, Gf128};
use std::time::Instant;

fn main() {
    let n = 1_000_000usize;
    let a: Vec<Gf128> = (0..n)
        .map(|i| Gf128(0x1234_5678_9abc_def0 + i as u128))
        .collect();
    let b: Vec<Gf128> = (0..n)
        .map(|i| Gf128(0x0f0f_0f0f_0f0f_0f0f ^ i as u128))
        .collect();
    // Warm.
    let mut acc = Gf128(0);
    for i in 0..1000 {
        acc += mul(a[i], b[i]);
    }
    let t0 = Instant::now();
    for i in 0..n {
        acc += mul(a[i], b[i]);
    }
    let dt = t0.elapsed().as_secs_f64();
    let rate = n as f64 / dt;
    println!(
        "scalar-path mul rate: {rate:.0} muls/s = {:.2} ns/mul (sink {acc:?})",
        dt * 1e9 / n as f64
    );
    // The AVX-512 4-lane batch.
    let mut dst = vec![Gf128(0); n];
    let t0 = Instant::now();
    let done = magnetar_field::avx::mulvv(&mut dst, &a, &b, n);
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "avx512 mulvv rate: {:.0} muls/s = {:.2} ns/mul (consumed {done}, sink {:?})",
        n as f64 / dt,
        dt * 1e9 / n as f64,
        dst[n - 1]
    );
}
