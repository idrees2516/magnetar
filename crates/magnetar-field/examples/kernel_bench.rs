//! Microbenchmark for the round-message kernels and dots: the deferred-
//! reduction forms against a reconstructed per-element-reduced form.
//! `cargo run --release -p magnetar-field --example kernel_bench -- [n]`.
use magnetar_field::avx;
use magnetar_field::{Acc256, Gf128, mul, ZERO};

fn main() {
    let n: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1 << 20);
    let mut seed = 0x243f6a8885a308d3u128;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let f1: Vec<Gf128> = (0..n + n / 2).map(|_| Gf128(next())).collect();
    let f2: Vec<Gf128> = (0..n + n / 2).map(|_| Gf128(next())).collect();
    let f3: Vec<Gf128> = (0..n + n / 2).map(|_| Gf128(next())).collect();
    let block = 1;
    let c0 = Gf128(next());

    // msg2: the new fused kernel.
    let t0 = std::time::Instant::now();
    let mut acc2 = [ZERO; 3];
    for _ in 0..10 {
        acc2 = [ZERO; 3];
        avx::msg2_batch(&mut acc2, c0, &f1, &f2, 0, block, n);
    }
    let dt2 = t0.elapsed().as_secs_f64() / 10.0;

    // msg2, the previous form: four full (reduced) products per block
    // through the public mul pipeline — the direct old-vs-new comparison.
    let t0 = std::time::Instant::now();
    let mut acc2o = [ZERO; 3];
    {
        #[allow(unsafe_code)]
        // SAFETY: same dispatch as msg2_batch's measured backend; the
        // feature set was confirmed by the detect probe above.
        unsafe {
            use std::arch::x86_64::{_mm512_loadu_si512, _mm512_setzero_si512, _mm512_xor_si512};
            let n4 = n / 4;
            let zero = _mm512_setzero_si512();
            let (mut a0, mut a1c, mut a2c) = (zero, zero, zero);
            for i in 0..n4 {
                let b = 4 * i;
                let a1v = _mm512_loadu_si512(f1.as_ptr().add(b).cast());
                let d1v = _mm512_xor_si512(
                    a1v,
                    _mm512_loadu_si512(f1.as_ptr().add(b + block).cast()),
                );
                let a2v = _mm512_loadu_si512(f2.as_ptr().add(b).cast());
                let d2v = _mm512_xor_si512(
                    a2v,
                    _mm512_loadu_si512(f2.as_ptr().add(b + block).cast()),
                );
                let x = avx::mul_mm512_public(a1v, a2v);
                let y = avx::mul_mm512_public(a1v, d2v);
                let z = avx::mul_mm512_public(d1v, a2v);
                let w = avx::mul_mm512_public(d1v, d2v);
                a0 = _mm512_xor_si512(a0, x);
                a1c = _mm512_xor_si512(a1c, _mm512_xor_si512(y, z));
                a2c = _mm512_xor_si512(a2c, w);
            }
            let mut r0 = [ZERO; 4];
            let mut r1 = [ZERO; 4];
            let mut r2 = [ZERO; 4];
            std::arch::x86_64::_mm512_storeu_si512(
                r0.as_mut_ptr().cast(),
                a0,
            );
            std::arch::x86_64::_mm512_storeu_si512(
                r1.as_mut_ptr().cast(),
                a1c,
            );
            std::arch::x86_64::_mm512_storeu_si512(
                r2.as_mut_ptr().cast(),
                a2c,
            );
            for o in 0..4 {
                acc2o[0] += mul(c0, r0[o]);
                acc2o[1] += mul(c0, r1[o]);
                acc2o[2] += mul(c0, r2[o]);
            }
        }
    }
    let dt2o = t0.elapsed().as_secs_f64();
    assert_eq!(acc2, acc2o, "old-vs-new msg2 mismatch");

    // msg2 reference: per-position scalar form (the engine's
    // generic2_one: `ca = c0·a1` folded first, 4 muls/position).
    let t0 = std::time::Instant::now();
    let mut refr2 = [ZERO; 3];
    for _ in 0..2 {
        refr2 = [ZERO; 3];
        for i in 0..n {
            let a1 = f1[i];
            let d1 = f1[i] + f1[i + block];
            let a2 = f2[i];
            let d2 = f2[i] + f2[i + block];
            let ca = mul(c0, a1);
            let cd1 = mul(c0, d1);
            refr2[0] += mul(ca, a2);
            refr2[1] += mul(ca, d2) + mul(cd1, a2);
            refr2[2] += mul(cd1, d2);
        }
    }
    let dtr2 = t0.elapsed().as_secs_f64() / 2.0;
    assert_eq!(acc2, refr2, "msg2 mismatch");

    // msg3: the new fused kernel.
    let t0 = std::time::Instant::now();
    let mut acc3 = [ZERO; 4];
    for _ in 0..10 {
        acc3 = [ZERO; 4];
        avx::msg3_batch(&mut acc3, c0, &f1, &f2, &f3, 0, block, n);
    }
    let dt3 = t0.elapsed().as_secs_f64() / 10.0;

    // msg3 reference: per-position scalar form (the engine's generic3_one
    // at `c0`, 10 muls/position).
    let t0 = std::time::Instant::now();
    let mut refr3 = [ZERO; 4];
    for _ in 0..2 {
        refr3 = [ZERO; 4];
        for i in 0..n {
            let a1 = f1[i];
            let d1 = f1[i] + f1[i + block];
            let a2 = f2[i];
            let d2 = f2[i] + f2[i + block];
            let a3 = f3[i];
            let d3 = f3[i] + f3[i + block];
            let a1a2 = mul(a1, a2);
            let a1d2 = mul(a1, d2);
            let d1a2 = mul(d1, a2);
            let d1d2 = mul(d1, d2);
            let s1 = a1d2 + d1a2;
            refr3[0] += mul(c0, mul(a1a2, a3));
            refr3[1] += mul(c0, mul(a1a2, d3) + mul(s1, a3));
            refr3[2] += mul(c0, mul(s1, d3) + mul(d1d2, a3));
            refr3[3] += mul(c0, mul(d1d2, d3));
        }
    }
    let dtr3 = t0.elapsed().as_secs_f64() / 2.0;
    assert_eq!(acc3, refr3, "msg3 mismatch");

    // dot_vv: the new deferred form against the scalar per-element form.
    let t0 = std::time::Instant::now();
    let mut d = ZERO;
    for _ in 0..10 {
        d = avx::dot_vv(&f1, &f2, n);
    }
    let dtd = t0.elapsed().as_secs_f64() / 10.0;
    let t0 = std::time::Instant::now();
    let mut dr = ZERO;
    for _ in 0..2 {
        dr = ZERO;
        for i in 0..n {
            dr += mul(f1[i], f2[i]);
        }
    }
    let dtrd = t0.elapsed().as_secs_f64() / 2.0;
    assert_eq!(d, dr, "dot mismatch");

    // Acc256 scalar discipline against per-element scalar mul.
    let t0 = std::time::Instant::now();
    let mut a = ZERO;
    for _ in 0..2 {
        a = {
            let mut acc = Acc256::zero();
            for i in 0..n {
                acc.mac(f1[i], f2[i]);
            }
            acc.get()
        };
    }
    let dta = t0.elapsed().as_secs_f64() / 2.0;
    assert_eq!(a, dr, "acc mismatch");

    println!("n = {n} positions (block = {block})");
    println!(
        "msg2_batch (3 unreduced, deferred): {:>8.3} ms  ({:>6.0} Mpos/s)",
        dt2 * 1e3,
        n as f64 / dt2 / 1e6
    );
    println!(
        "msg2 previous (4 full muls):       {:>8.3} ms  ({:>6.0} Mpos/s)",
        dt2o * 1e3,
        n as f64 / dt2o / 1e6
    );
    println!(
        "msg2 scalar   (4 muls/pos):        {:>8.3} ms  ({:>6.0} Mpos/s)",
        dtr2 * 1e3,
        n as f64 / dtr2 / 1e6
    );
    println!(
        "msg3_batch (3+5, deferred):       {:>8.3} ms  ({:>6.0} Mpos/s)",
        dt3 * 1e3,
        n as f64 / dt3 / 1e6
    );
    println!(
        "msg3 scalar   (10 muls/pos):      {:>8.3} ms  ({:>6.0} Mpos/s)",
        dtr3 * 1e3,
        n as f64 / dtr3 / 1e6
    );
    println!(
        "dot_vv      (deferred SIMD):      {:>8.3} ms  ({:>6.0} Mpos/s)",
        dtd * 1e3,
        n as f64 / dtd / 1e6
    );
    println!(
        "dot scalar  (mul per pos):        {:>8.3} ms  ({:>6.0} Mpos/s)",
        dtrd * 1e3,
        n as f64 / dtrd / 1e6
    );
    println!(
        "Acc256 scalar discipline:         {:>8.3} ms  ({:>6.0} Mpos/s)",
        dta * 1e3,
        n as f64 / dta / 1e6
    );
}
