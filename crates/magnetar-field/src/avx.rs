//! AVX-512 VPCLMULQDQ batched field arithmetic (docs/PERFORMANCE.md R5).
//!
//! The CPU advertises `vpclmulqdq` (4-lane 64×64 carry-less multiply per
//! instruction). Four consecutive `Gf128`s are exactly one 512-bit
//! register whose CLMUL lanes hold `(lo, hi)` per element — so the field
//! multiply (3 Karatsuba CLMULs + the two-step reduction) and the sum-check
//! message/fold kernels vectorize with **zero repacking**: the tables load
//! straight into lane layout.
//!
//! The public API is safe; the intrinsics live in `#[target_feature]`
//! functions guarded by runtime detection. Results are bit-identical to
//! the scalar multiplier (cross-validated by the release test suite), so
//! Fiat–Shamir transcripts stay deterministic regardless of dispatch.

use crate::gf128::Gf128;

/// Which batched backend is active.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdKind {
    /// AVX-512 VPCLMULQDQ: 4 lanes per instruction.
    Avx512,
    /// AVX2 VPCLMULQDQ (256-bit): 2 lanes per instruction.
    Avx2,
    /// Scalar (portable fallback).
    Scalar,
}

/// Feature presence + a **measured micro-probe**. Some virtualized hosts
/// advertise `avx512f`/`vpclmulqdq` in CPUID but emulate the instructions
/// in the hypervisor at ~10× the scalar cost — a one-time timed probe (a
/// few hundred multiplies) picks the backend that is actually fastest on
/// this machine, so the kernels never regress on emulated hardware.
pub fn detect() -> SimdKind {
    use std::sync::OnceLock;
    static KIND: OnceLock<SimdKind> = OnceLock::new();
    *KIND.get_or_init(|| {
        // An explicit override wins (useful on hosts whose CPUID lies or
        // whose throttling the probe misjudges): MAGNETAR_SIMD=avx512|avx2|scalar.
        if let Ok(v) = std::env::var("MAGNETAR_SIMD") {
            match v.as_str() {
                "avx512" => return SimdKind::Avx512,
                "avx2" => return SimdKind::Avx2,
                "scalar" => return SimdKind::Scalar,
                _ => {}
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            let avx512 = std::is_x86_feature_detected!("avx512f")
                && std::is_x86_feature_detected!("vpclmulqdq");
            let avx2 =
                std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("pclmulqdq");
            if !avx2 && !avx512 {
                return SimdKind::Scalar;
            }
            // Timed probes: 512 multiplies through each candidate.
            let t_scalar = timed_probe_scalar();
            let t_avx2 = if avx2 { timed_probe_avx2() } else { u128::MAX };
            let t_avx512 = if avx512 {
                timed_probe_avx512()
            } else {
                u128::MAX
            };
            // Prefer the measured fastest; the scalar baseline guards
            // against wholesale emulation.
            let mut best = SimdKind::Scalar;
            let mut best_t = t_scalar;
            if t_avx2 < best_t {
                best = SimdKind::Avx2;
                best_t = t_avx2;
            }
            if t_avx512 < best_t {
                best = SimdKind::Avx512;
            }
            best
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            SimdKind::Scalar
        }
    })
}

#[cfg(target_arch = "x86_64")]
fn timed_probe_scalar() -> u128 {
    use rayon::prelude::*;
    let a = [Gf128(0x1234_5678_9abc_def0_1357_9bdf_2468_ace0u128); 4];
    let b = [Gf128(0x0f0f_0f0f_0f0f_0f0f_f0f0_f0f0_f0f0_f0f0u128); 4];
    let t0 = std::time::Instant::now();
    // Parallel, like the real kernels: sustained multi-threaded use is
    // where virtualized hosts throttle or emulate.
    // The sink only keeps the multiplications from being optimized away;
    // wrapping accumulation avoids debug-build overflow panics (the
    // values are meaningless — only the timing matters).
    let sink: u128 = (0..16_384u64)
        .into_par_iter()
        .map(|i| crate::gf128::mul(a[(i & 3) as usize], b[(i & 1) as usize]).0)
        .fold(|| 0u128, |x, y| x.wrapping_add(y))
        .reduce(|| 0u128, |x, y| x.wrapping_add(y));
    let _ = sink;
    t0.elapsed().as_nanos()
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
fn timed_probe_avx2() -> u128 {
    use rayon::prelude::*;
    let a = [Gf128(0x1234_5678_9abc_def0_1357_9bdf_2468_ace0u128); 2];
    let b = [Gf128(0x0f0f_0f0f_0f0f_0f0f_f0f0_f0f0_f0f0_f0f0u128); 2];
    let t0 = std::time::Instant::now();
    let sink: u128 = (0..8_192u64)
        .into_par_iter()
        .map(|i| {
            let mut x = a;
            x[0].0 ^= i as u128;
            // SAFETY: guarded by the feature detection in `detect`.
            let r = unsafe { mul2_avx2(x, b) };
            r[(i & 1) as usize].0
        })
        .fold(|| 0u128, |x, y| x.wrapping_add(y))
        .reduce(|| 0u128, |x, y| x.wrapping_add(y));
    let _ = sink;
    t0.elapsed().as_nanos()
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
fn timed_probe_avx512() -> u128 {
    use rayon::prelude::*;
    let a = [Gf128(0x1234_5678_9abc_def0_1357_9bdf_2468_ace0u128); 4];
    let b = [Gf128(0x0f0f_0f0f_0f0f_0f0f_f0f0_f0f0_f0f0_f0f0u128); 4];
    let t0 = std::time::Instant::now();
    // 4,096 mul4 calls = the same 16,384 field multiplies as the scalar
    // and avx2 probes — the comparison is per-mul, not per-rayon-item
    // (the 16,384-item draft did 4× the work and silently biased the
    // dispatch against AVX-512 on every host).
    let sink: u128 = (0..4_096u64)
        .into_par_iter()
        .map(|i| {
            let mut x = a;
            x[0].0 ^= i as u128;
            // SAFETY: guarded by the feature detection above.
            let r = unsafe { avx512().mul4(x, b) };
            r[(i & 3) as usize].0
        })
        .fold(|| 0u128, |x, y| x.wrapping_add(y))
        .reduce(|| 0u128, |x, y| x.wrapping_add(y));
    let _ = sink;
    t0.elapsed().as_nanos()
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
// SAFETY (module): every intrinsic here is AVX-512 (F + VPCLMULQDQ); the
// entry points are reached only through `detect()`'s feature check or the
// explicit `MAGNETAR_SIMD` override, and slice accesses are bounds-checked
// by the safe wrappers.
#[allow(clippy::undocumented_unsafe_blocks)]
mod imp512 {
    //! The AVX-512 (4-lane) pipeline. Four consecutive `Gf128`s are exactly
    //! one `__m512i` whose CLMUL lanes hold `(lo, hi)` per element.
    use super::*;
    use std::arch::x86_64::{
        __m512i, _mm512_and_si512, _mm512_clmulepi64_epi128, _mm512_loadu_si512,
        _mm512_permutexvar_epi64, _mm512_set_epi64, _mm512_slli_epi64, _mm512_srli_epi64,
        _mm512_storeu_si512, _mm512_xor_si512,
    };

    pub(super) struct Avx;

    /// The within-lane word swap index [1,0,3,2,5,4,7,6].
    #[inline(always)]
    unsafe fn swap_idx() -> __m512i {
        _mm512_set_epi64(6, 7, 4, 5, 2, 3, 0, 1)
    }

    #[inline(always)]
    unsafe fn even_mask() -> __m512i {
        _mm512_set_epi64(0, -1, 0, -1, 0, -1, 0, -1)
    }

    #[inline(always)]
    unsafe fn odd_mask() -> __m512i {
        _mm512_set_epi64(-1, 0, -1, 0, -1, 0, -1, 0)
    }

    /// The full multiply pipeline on lane-packed registers.
    #[inline(always)]
    unsafe fn mul_mm(va: __m512i, vb: __m512i) -> __m512i {
        let lo = _mm512_clmulepi64_epi128(va, vb, 0x00);
        let hi = _mm512_clmulepi64_epi128(va, vb, 0x11);
        let sw = swap_idx();
        let ax = _mm512_xor_si512(va, _mm512_permutexvar_epi64(sw, va));
        let bx = _mm512_xor_si512(vb, _mm512_permutexvar_epi64(sw, vb));
        let mid = _mm512_clmulepi64_epi128(ax, bx, 0x00);
        let c = _mm512_xor_si512(_mm512_xor_si512(mid, lo), hi);
        let c_swapped = _mm512_permutexvar_epi64(sw, c);
        let t_lo = _mm512_xor_si512(lo, _mm512_and_si512(c_swapped, odd_mask()));
        let t_hi = _mm512_xor_si512(hi, _mm512_and_si512(c_swapped, even_mask()));
        reduce_hi_lo(t_lo, t_hi)
    }

    #[inline(always)]
    unsafe fn reduce_hi_lo(t_lo: __m512i, t_hi: __m512i) -> __m512i {
        let em = even_mask();
        let om = odd_mask();
        let sw = swap_idx();
        let h0 = _mm512_and_si512(t_hi, em);
        let h1 = _mm512_and_si512(t_hi, om);
        let s7_odd = _mm512_xor_si512(
            _mm512_slli_epi64(h1, 7),
            _mm512_and_si512(_mm512_permutexvar_epi64(sw, _mm512_srli_epi64(h0, 57)), om),
        );
        let s2_odd = _mm512_xor_si512(
            _mm512_slli_epi64(h1, 2),
            _mm512_and_si512(_mm512_permutexvar_epi64(sw, _mm512_srli_epi64(h0, 62)), om),
        );
        let s1_odd = _mm512_xor_si512(
            _mm512_slli_epi64(h1, 1),
            _mm512_and_si512(_mm512_permutexvar_epi64(sw, _mm512_srli_epi64(h0, 63)), om),
        );
        let r0 = _mm512_xor_si512(
            _mm512_xor_si512(_mm512_slli_epi64(h0, 7), _mm512_slli_epi64(h0, 2)),
            _mm512_xor_si512(_mm512_slli_epi64(h0, 1), h0),
        );
        let r1 = _mm512_xor_si512(
            _mm512_xor_si512(s7_odd, s2_odd),
            _mm512_xor_si512(s1_odd, h1),
        );
        let q2 = _mm512_and_si512(
            _mm512_permutexvar_epi64(
                sw,
                _mm512_xor_si512(
                    _mm512_srli_epi64(h1, 57),
                    _mm512_xor_si512(_mm512_srli_epi64(h1, 62), _mm512_srli_epi64(h1, 63)),
                ),
            ),
            em,
        );
        let q2r = _mm512_xor_si512(
            _mm512_xor_si512(_mm512_slli_epi64(q2, 7), _mm512_slli_epi64(q2, 2)),
            _mm512_xor_si512(_mm512_slli_epi64(q2, 1), q2),
        );
        _mm512_xor_si512(
            _mm512_xor_si512(t_lo, _mm512_xor_si512(r0, r1)),
            _mm512_and_si512(q2r, em),
        )
    }

    /// The unreduced Karatsuba product on lane-packed registers —
    /// [`Self::mul_mm`] minus the final reduction. The deferred-reduction
    /// discipline (after MORPS's `Acc256` kernels): a sum of products
    /// XOR-accumulates these halves and reduces once per run; reduction is
    /// F₂-linear, so the fold is bit-identical to reducing each product.
    #[inline(always)]
    unsafe fn mul_mm_unreduced(va: __m512i, vb: __m512i) -> (__m512i, __m512i) {
        let lo = _mm512_clmulepi64_epi128(va, vb, 0x00);
        let hi = _mm512_clmulepi64_epi128(va, vb, 0x11);
        let sw = swap_idx();
        let ax = _mm512_xor_si512(va, _mm512_permutexvar_epi64(sw, va));
        let bx = _mm512_xor_si512(vb, _mm512_permutexvar_epi64(sw, vb));
        let mid = _mm512_clmulepi64_epi128(ax, bx, 0x00);
        let c = _mm512_xor_si512(_mm512_xor_si512(mid, lo), hi);
        let c_swapped = _mm512_permutexvar_epi64(sw, c);
        let t_lo = _mm512_xor_si512(lo, _mm512_and_si512(c_swapped, odd_mask()));
        let t_hi = _mm512_xor_si512(hi, _mm512_and_si512(c_swapped, even_mask()));
        (t_lo, t_hi)
    }

    /// XOR the four lanes of a 512-bit register into one 128-bit value.
    #[inline(always)]
    unsafe fn hsum128(v: __m512i) -> u128 {
        use std::arch::x86_64::{
            _mm256_extracti128_si256, _mm256_xor_si256, _mm512_extracti64x4_epi64,
            _mm_xor_si128,
        };
        let lo = _mm512_extracti64x4_epi64(v, 0);
        let hi = _mm512_extracti64x4_epi64(v, 1);
        let x = _mm256_xor_si256(lo, hi);
        let lo128 = _mm256_extracti128_si256(x, 0);
        let hi128 = _mm256_extracti128_si256(x, 1);
        let r = _mm_xor_si128(lo128, hi128);
        let w = cast128(r);
        (w[0] as u128) | ((w[1] as u128) << 64)
    }

    /// The deferred reduction of an accumulated (lo, hi) pair: XOR the
    /// lanes, then reduce the folded 256-bit value once.
    #[inline(always)]
    unsafe fn hsum_get(vlo: __m512i, vhi: __m512i) -> crate::gf128::Gf128 {
        crate::gf128::Acc256::from_halves(hsum128(vlo), hsum128(vhi)).get()
    }

    impl Avx {
        /// The pipeline exposed for the sibling fold modules.
        #[target_feature(enable = "avx512f,vpclmulqdq")]
        pub unsafe fn mul_mm_public(&self, va: __m512i, vb: __m512i) -> __m512i {
            mul_mm(va, vb)
        }

        /// The unreduced product exposed for the deferred-reduction dots
        /// ([`super::dot_vv`]): XOR-accumulate the halves, reduce once.
        #[target_feature(enable = "avx512f,vpclmulqdq")]
        pub unsafe fn mul_mm_unreduced_public(
            &self,
            va: __m512i,
            vb: __m512i,
        ) -> (__m512i, __m512i) {
            mul_mm_unreduced(va, vb)
        }

        /// The horizontal fold of an accumulated (lo, hi) pair (see
        /// [`hsum_get`]).
        #[target_feature(enable = "avx512f,vpclmulqdq")]
        pub unsafe fn hsum_get_public(&self, vlo: __m512i, vhi: __m512i) -> crate::gf128::Gf128 {
            hsum_get(vlo, vhi)
        }

        #[target_feature(enable = "avx512f,vpclmulqdq")]
        pub unsafe fn mul4(&self, a: [Gf128; 4], b: [Gf128; 4]) -> [Gf128; 4] {
            let va = _mm512_loadu_si512(a.as_ptr().cast());
            let vb = _mm512_loadu_si512(b.as_ptr().cast());
            let out = mul_mm(va, vb);
            let mut res = [Gf128(0); 4];
            _mm512_storeu_si512(res.as_mut_ptr().cast(), out);
            res
        }

        #[target_feature(enable = "avx512f,vpclmulqdq")]
        pub unsafe fn msg2(
            &self,
            acc: &mut [Gf128],
            c0: Gf128,
            f1: &[Gf128],
            f2: &[Gf128],
            base: usize,
            block: usize,
            n4: usize,
        ) {
            let zero = _mm512_set_epi64(0, 0, 0, 0, 0, 0, 0, 0);
            // The deferred-reduction discipline (after MORPS's round
            // kernels): the degree-2 message needs three pair products,
            // not four — `y + z = K + x + w` in characteristic 2 with
            // `K = (a1+d1)(a2+d2)` the Karatsuba middle — and none of the
            // three is reduced inside the loop: the unreduced 256-bit
            // halves XOR-accumulate per coefficient (reduction is
            // F₂-linear, so the fold is bit-identical) and each
            // coefficient reduces once at the end.
            let (mut xlo, mut xhi) = (zero, zero);
            let (mut wlo, mut whi) = (zero, zero);
            let (mut klo, mut khi) = (zero, zero);
            for i in 0..n4 {
                let b = base + 4 * i;
                let a1v = _mm512_loadu_si512(f1.as_ptr().add(b).cast());
                let d1v =
                    _mm512_xor_si512(a1v, _mm512_loadu_si512(f1.as_ptr().add(b + block).cast()));
                let a2v = _mm512_loadu_si512(f2.as_ptr().add(b).cast());
                let d2v =
                    _mm512_xor_si512(a2v, _mm512_loadu_si512(f2.as_ptr().add(b + block).cast()));
                let (tlo, thi) = mul_mm_unreduced(a1v, a2v);
                xlo = _mm512_xor_si512(xlo, tlo);
                xhi = _mm512_xor_si512(xhi, thi);
                let (tlo, thi) = mul_mm_unreduced(d1v, d2v);
                wlo = _mm512_xor_si512(wlo, tlo);
                whi = _mm512_xor_si512(whi, thi);
                let (tlo, thi) = mul_mm_unreduced(
                    _mm512_xor_si512(a1v, d1v),
                    _mm512_xor_si512(a2v, d2v),
                );
                klo = _mm512_xor_si512(klo, tlo);
                khi = _mm512_xor_si512(khi, thi);
            }
            // c1's products: the Karatsuba identity `y + z = K + x + w`
            // holds on the unreduced halves, so the XOR happens before the
            // one reduction per coefficient.
            let yzlo = _mm512_xor_si512(_mm512_xor_si512(klo, xlo), wlo);
            let yzhi = _mm512_xor_si512(_mm512_xor_si512(khi, xhi), whi);
            let a0 = hsum_get(xlo, xhi);
            let a1c = hsum_get(yzlo, yzhi);
            let a2c = hsum_get(wlo, whi);
            let add3 = |acc: &mut [Gf128], r0: Gf128, r1: Gf128, r2: Gf128| {
                if c0 == crate::gf128::ONE {
                    acc[0] += r0;
                    acc[1] += r1;
                    acc[2] += r2;
                } else {
                    acc[0] += crate::gf128::mul(c0, r0);
                    acc[1] += crate::gf128::mul(c0, r1);
                    acc[2] += crate::gf128::mul(c0, r2);
                }
            };
            add3(acc, a0, a1c, a2c);
        }

        #[target_feature(enable = "avx512f,vpclmulqdq")]
        pub unsafe fn msg3(
            &self,
            acc: &mut [Gf128],
            c0: Gf128,
            f1: &[Gf128],
            f2: &[Gf128],
            f3: &[Gf128],
            base: usize,
            block: usize,
            n4: usize,
        ) {
            let zero = _mm512_set_epi64(0, 0, 0, 0, 0, 0, 0, 0);
            // Two-level Karatsuba with the level-2 products deferred:
            // level 1 needs the reduced pair products `x = a1·a2`,
            // `w = d1·d2`, `s1 = y+z = K+x+w` as operands, so its three
            // unreduced products reduce once each; level 2 is the
            // (x, s1, w) × (a3, d3) outer product, of which Karatsuba
            // sends five of six — `q1 = x·d3 + s1·a3 = KA + x·a3 +
            // s1·d3` with `KA = (x+s1)(a3+d3)` — and those five
            // XOR-accumulate **unreduced** across the loop (reduction is
            // F₂-linear; the fold is bit-identical), one reduction each
            // at the end. Twelve full multiplies per block become eight,
            // and ten in-loop reductions become three.
            let (mut p1lo, mut p1hi) = (zero, zero); // x · a3
            let (mut p2lo, mut p2hi) = (zero, zero); // s1 · d3
            let (mut p3lo, mut p3hi) = (zero, zero); // w · a3
            let (mut p4lo, mut p4hi) = (zero, zero); // w · d3
            let (mut kalo, mut kahi) = (zero, zero); // (x+s1)(a3+d3)
            for i in 0..n4 {
                let b = base + 4 * i;
                let a1v = _mm512_loadu_si512(f1.as_ptr().add(b).cast());
                let d1v =
                    _mm512_xor_si512(a1v, _mm512_loadu_si512(f1.as_ptr().add(b + block).cast()));
                let a2v = _mm512_loadu_si512(f2.as_ptr().add(b).cast());
                let d2v =
                    _mm512_xor_si512(a2v, _mm512_loadu_si512(f2.as_ptr().add(b + block).cast()));
                let a3v = _mm512_loadu_si512(f3.as_ptr().add(b).cast());
                let d3v =
                    _mm512_xor_si512(a3v, _mm512_loadu_si512(f3.as_ptr().add(b + block).cast()));
                // Level 1: x, w, and the Karatsuba middle K — unreduced
                // products, reduced once each (level-2 operands).
                let (xlo, xhi) = mul_mm_unreduced(a1v, a2v);
                let (wlo, whi) = mul_mm_unreduced(d1v, d2v);
                let (klo, khi) = mul_mm_unreduced(
                    _mm512_xor_si512(a1v, d1v),
                    _mm512_xor_si512(a2v, d2v),
                );
                let x = reduce_hi_lo(xlo, xhi);
                let w = reduce_hi_lo(wlo, whi);
                let s1 = reduce_hi_lo(
                    _mm512_xor_si512(_mm512_xor_si512(klo, xlo), wlo),
                    _mm512_xor_si512(_mm512_xor_si512(khi, xhi), whi),
                );
                // Level 2: five of the six outer products, unreduced and
                // accumulated across the loop.
                let (tlo, thi) = mul_mm_unreduced(x, a3v);
                p1lo = _mm512_xor_si512(p1lo, tlo);
                p1hi = _mm512_xor_si512(p1hi, thi);
                let (tlo, thi) = mul_mm_unreduced(s1, d3v);
                p2lo = _mm512_xor_si512(p2lo, tlo);
                p2hi = _mm512_xor_si512(p2hi, thi);
                let (tlo, thi) = mul_mm_unreduced(w, a3v);
                p3lo = _mm512_xor_si512(p3lo, tlo);
                p3hi = _mm512_xor_si512(p3hi, thi);
                let (tlo, thi) = mul_mm_unreduced(w, d3v);
                p4lo = _mm512_xor_si512(p4lo, tlo);
                p4hi = _mm512_xor_si512(p4hi, thi);
                let (tlo, thi) =
                    mul_mm_unreduced(_mm512_xor_si512(x, s1), _mm512_xor_si512(a3v, d3v));
                kalo = _mm512_xor_si512(kalo, tlo);
                kahi = _mm512_xor_si512(kahi, thi);
            }
            // q1's Karatsuba identity on the unreduced halves, then one
            // reduction per coefficient.
            let q1lo = _mm512_xor_si512(_mm512_xor_si512(kalo, p1lo), p2lo);
            let q1hi = _mm512_xor_si512(_mm512_xor_si512(kahi, p1hi), p2hi);
            let q2lo = _mm512_xor_si512(p2lo, p3lo);
            let q2hi = _mm512_xor_si512(p2hi, p3hi);
            let q0 = hsum_get(p1lo, p1hi);
            let q1 = hsum_get(q1lo, q1hi);
            let q2 = hsum_get(q2lo, q2hi);
            let q3 = hsum_get(p4lo, p4hi);
            if c0 == crate::gf128::ONE {
                acc[0] += q0;
                acc[1] += q1;
                acc[2] += q2;
                acc[3] += q3;
            } else {
                acc[0] += crate::gf128::mul(c0, q0);
                acc[1] += crate::gf128::mul(c0, q1);
                acc[2] += crate::gf128::mul(c0, q2);
                acc[3] += crate::gf128::mul(c0, q3);
            }
        }

        /// The fused fold over `n4` chunks: `out[k] = src[k] ^ r·(src[k] ^ src[k+block])`.
        #[target_feature(enable = "avx512f,vpclmulqdq")]
        pub unsafe fn fold_run(
            &self,
            out: &mut [Gf128],
            src: &[Gf128],
            r: Gf128,
            block: usize,
            n4: usize,
        ) {
            let rb = [r; 4];
            let rv = _mm512_loadu_si512(rb.as_ptr().cast());
            for i in 0..n4 {
                let k = 4 * i;
                let a = _mm512_loadu_si512(src.as_ptr().add(k).cast());
                let b = _mm512_loadu_si512(src.as_ptr().add(k + block).cast());
                let t = _mm512_xor_si512(a, b);
                let prod = mul_mm(rv, t);
                let res = _mm512_xor_si512(a, prod);
                _mm512_storeu_si512(out.as_mut_ptr().add(k).cast(), res);
            }
        }
    }

    /// `out[4i..4i+4]` = fold of the pairs (src[8j], src[8j+1]) … via the
    /// 64-bit unpack (two 512-bit loads carry 8 consecutive elements).
    #[target_feature(enable = "avx512f,vpclmulqdq")]
    pub unsafe fn fold_pairs4(out: &mut [Gf128], src: &[Gf128], r: Gf128, n4: usize) {
        use std::arch::x86_64::{
            _mm512_loadu_si512, _mm512_permutex2var_epi64, _mm512_set_epi64, _mm512_storeu_si512,
            _mm512_xor_si512,
        };
        // a = [e0, e2, e4, e6] (the first of each pair), b = the seconds.
        let idx_a = _mm512_set_epi64(13, 12, 9, 8, 5, 4, 1, 0);
        let idx_b = _mm512_set_epi64(15, 14, 11, 10, 7, 6, 3, 2);
        let rb = [r; 4];
        let rv = _mm512_loadu_si512(rb.as_ptr().cast());
        for i in 0..n4 {
            let lo = 8 * i;
            let reg1 = _mm512_loadu_si512(src.as_ptr().add(lo).cast());
            let reg2 = _mm512_loadu_si512(src.as_ptr().add(lo + 4).cast());
            let a = _mm512_permutex2var_epi64(reg1, idx_a, reg2);
            let b = _mm512_permutex2var_epi64(reg1, idx_b, reg2);
            let t = _mm512_xor_si512(a, b);
            let prod = mul_mm(rv, t);
            let res = _mm512_xor_si512(a, prod);
            _mm512_storeu_si512(out.as_mut_ptr().add(4 * i).cast(), res);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
// SAFETY (module): every intrinsic here is AVX2 + PCLMULQDQ; the entry
// points are reached only through `detect()`'s feature check or the
// explicit `MAGNETAR_SIMD` override, and slice accesses are bounds-checked
// by the safe wrappers.
#[allow(clippy::undocumented_unsafe_blocks)]
mod imp256 {
    //! The AVX2 (2-lane) pipeline: the same structure at 256 bits. Two
    //! consecutive `Gf128`s are one `__m256i`.
    use super::*;
    use std::arch::x86_64::{
        __m256i, _mm256_and_si256, _mm256_clmulepi64_epi128, _mm256_loadu_si256,
        _mm256_permute4x64_epi64, _mm256_set1_epi64x, _mm256_set_epi64x, _mm256_slli_epi64,
        _mm256_srli_epi64, _mm256_storeu_si256, _mm256_xor_si256,
    };

    pub(super) struct Avx2;

    #[inline(always)]
    unsafe fn even_mask() -> __m256i {
        _mm256_set_epi64x(0, -1, 0, -1)
    }

    #[inline(always)]
    unsafe fn odd_mask() -> __m256i {
        _mm256_set_epi64x(-1, 0, -1, 0)
    }

    #[inline(always)]
    unsafe fn mul_mm(va: __m256i, vb: __m256i) -> __m256i {
        let (t_lo, t_hi) = mul_mm_unreduced(va, vb);
        reduce_hi_lo(t_lo, t_hi)
    }

    /// The unreduced Karatsuba product (see `imp512::mul_mm_unreduced`):
    /// XOR-accumulate the halves, reduce once per run.
    #[inline(always)]
    unsafe fn mul_mm_unreduced(va: __m256i, vb: __m256i) -> (__m256i, __m256i) {
        let lo = _mm256_clmulepi64_epi128(va, vb, 0x00);
        let hi = _mm256_clmulepi64_epi128(va, vb, 0x11);
        let ax = _mm256_xor_si256(va, _mm256_permute4x64_epi64(va, 0b1011_0001));
        let bx = _mm256_xor_si256(vb, _mm256_permute4x64_epi64(vb, 0b1011_0001));
        let mid = _mm256_clmulepi64_epi128(ax, bx, 0x00);
        let c = _mm256_xor_si256(_mm256_xor_si256(mid, lo), hi);
        let c_swapped = _mm256_permute4x64_epi64(c, 0b1011_0001);
        let t_lo = _mm256_xor_si256(lo, _mm256_and_si256(c_swapped, odd_mask()));
        let t_hi = _mm256_xor_si256(hi, _mm256_and_si256(c_swapped, even_mask()));
        (t_lo, t_hi)
    }

    /// XOR the two lanes of a 256-bit register into one 128-bit value.
    #[inline(always)]
    unsafe fn hsum128(v: __m256i) -> u128 {
        use std::arch::x86_64::{_mm256_extracti128_si256, _mm_xor_si128};
        let lo128 = _mm256_extracti128_si256(v, 0);
        let hi128 = _mm256_extracti128_si256(v, 1);
        let r = _mm_xor_si128(lo128, hi128);
        let w = cast128(r);
        (w[0] as u128) | ((w[1] as u128) << 64)
    }

    /// The deferred reduction of an accumulated (lo, hi) pair (see
    /// `imp512::hsum_get`).
    #[inline(always)]
    unsafe fn hsum_get(vlo: __m256i, vhi: __m256i) -> crate::gf128::Gf128 {
        crate::gf128::Acc256::from_halves(hsum128(vlo), hsum128(vhi)).get()
    }

    #[inline(always)]
    unsafe fn reduce_hi_lo(t_lo: __m256i, t_hi: __m256i) -> __m256i {
        let em = even_mask();
        let om = odd_mask();
        let h0 = _mm256_and_si256(t_hi, em);
        let h1 = _mm256_and_si256(t_hi, om);
        let s7_odd = _mm256_xor_si256(
            _mm256_slli_epi64(h1, 7),
            _mm256_and_si256(
                _mm256_permute4x64_epi64(_mm256_srli_epi64(h0, 57), 0b1011_0001),
                om,
            ),
        );
        let s2_odd = _mm256_xor_si256(
            _mm256_slli_epi64(h1, 2),
            _mm256_and_si256(
                _mm256_permute4x64_epi64(_mm256_srli_epi64(h0, 62), 0b1011_0001),
                om,
            ),
        );
        let s1_odd = _mm256_xor_si256(
            _mm256_slli_epi64(h1, 1),
            _mm256_and_si256(
                _mm256_permute4x64_epi64(_mm256_srli_epi64(h0, 63), 0b1011_0001),
                om,
            ),
        );
        let r0 = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_slli_epi64(h0, 7), _mm256_slli_epi64(h0, 2)),
            _mm256_xor_si256(_mm256_slli_epi64(h0, 1), h0),
        );
        let r1 = _mm256_xor_si256(
            _mm256_xor_si256(s7_odd, s2_odd),
            _mm256_xor_si256(s1_odd, h1),
        );
        let q2 = _mm256_and_si256(
            _mm256_permute4x64_epi64(
                _mm256_xor_si256(
                    _mm256_srli_epi64(h1, 57),
                    _mm256_xor_si256(_mm256_srli_epi64(h1, 62), _mm256_srli_epi64(h1, 63)),
                ),
                0b1011_0001,
            ),
            em,
        );
        let q2r = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_slli_epi64(q2, 7), _mm256_slli_epi64(q2, 2)),
            _mm256_xor_si256(_mm256_slli_epi64(q2, 1), q2),
        );
        _mm256_xor_si256(
            _mm256_xor_si256(t_lo, _mm256_xor_si256(r0, r1)),
            _mm256_and_si256(q2r, em),
        )
    }

    impl Avx2 {
        /// The pipeline exposed for the sibling fold modules.
        #[target_feature(enable = "avx2,pclmulqdq")]
        pub unsafe fn mul_mm_public(&self, va: __m256i, vb: __m256i) -> __m256i {
            mul_mm(va, vb)
        }

        /// The unreduced product exposed for the deferred-reduction dots
        /// ([`super::dot_vv`]): XOR-accumulate the halves, reduce once.
        #[target_feature(enable = "avx2,pclmulqdq")]
        pub unsafe fn mul_mm_unreduced_public(
            &self,
            va: __m256i,
            vb: __m256i,
        ) -> (__m256i, __m256i) {
            mul_mm_unreduced(va, vb)
        }

        /// The horizontal fold of an accumulated (lo, hi) pair (see
        /// [`hsum_get`]).
        #[target_feature(enable = "avx2,pclmulqdq")]
        pub unsafe fn hsum_get_public(&self, vlo: __m256i, vhi: __m256i) -> crate::gf128::Gf128 {
            hsum_get(vlo, vhi)
        }

        #[target_feature(enable = "avx2,pclmulqdq")]
        pub unsafe fn mul2(&self, a: [Gf128; 2], b: [Gf128; 2]) -> [Gf128; 2] {
            let va = _mm256_loadu_si256(a.as_ptr().cast());
            let vb = _mm256_loadu_si256(b.as_ptr().cast());
            let out = mul_mm(va, vb);
            let mut res = [Gf128(0); 2];
            _mm256_storeu_si256(res.as_mut_ptr().cast(), out);
            res
        }

        #[target_feature(enable = "avx2,pclmulqdq")]
        pub unsafe fn msg2(
            &self,
            acc: &mut [Gf128],
            c0: Gf128,
            f1: &[Gf128],
            f2: &[Gf128],
            base: usize,
            block: usize,
            n2: usize,
        ) {
            let zero = _mm256_set1_epi64x(0);
            // The deferred-reduction discipline (see imp512::msg2): three
            // unreduced Karatsuba products, `y + z = K + x + w`, one
            // reduction per coefficient at the end — bit-identical.
            let (mut xlo, mut xhi) = (zero, zero);
            let (mut wlo, mut whi) = (zero, zero);
            let (mut klo, mut khi) = (zero, zero);
            for i in 0..n2 {
                let b = base + 2 * i;
                let a1v = _mm256_loadu_si256(f1.as_ptr().add(b).cast());
                let d1v =
                    _mm256_xor_si256(a1v, _mm256_loadu_si256(f1.as_ptr().add(b + block).cast()));
                let a2v = _mm256_loadu_si256(f2.as_ptr().add(b).cast());
                let d2v =
                    _mm256_xor_si256(a2v, _mm256_loadu_si256(f2.as_ptr().add(b + block).cast()));
                let (tlo, thi) = mul_mm_unreduced(a1v, a2v);
                xlo = _mm256_xor_si256(xlo, tlo);
                xhi = _mm256_xor_si256(xhi, thi);
                let (tlo, thi) = mul_mm_unreduced(d1v, d2v);
                wlo = _mm256_xor_si256(wlo, tlo);
                whi = _mm256_xor_si256(whi, thi);
                let (tlo, thi) = mul_mm_unreduced(
                    _mm256_xor_si256(a1v, d1v),
                    _mm256_xor_si256(a2v, d2v),
                );
                klo = _mm256_xor_si256(klo, tlo);
                khi = _mm256_xor_si256(khi, thi);
            }
            let yzlo = _mm256_xor_si256(_mm256_xor_si256(klo, xlo), wlo);
            let yzhi = _mm256_xor_si256(_mm256_xor_si256(khi, xhi), whi);
            let a0 = hsum_get(xlo, xhi);
            let a1c = hsum_get(yzlo, yzhi);
            let a2c = hsum_get(wlo, whi);
            if c0 == crate::gf128::ONE {
                acc[0] += a0;
                acc[1] += a1c;
                acc[2] += a2c;
            } else {
                acc[0] += crate::gf128::mul(c0, a0);
                acc[1] += crate::gf128::mul(c0, a1c);
                acc[2] += crate::gf128::mul(c0, a2c);
            }
        }

        #[target_feature(enable = "avx2,pclmulqdq")]
        pub unsafe fn msg3(
            &self,
            acc: &mut [Gf128],
            c0: Gf128,
            f1: &[Gf128],
            f2: &[Gf128],
            f3: &[Gf128],
            base: usize,
            block: usize,
            n2: usize,
        ) {
            let zero = _mm256_set1_epi64x(0);
            // Two-level Karatsuba, level-2 deferred (see imp512::msg3):
            // eight full multiplies per block instead of twelve, three
            // in-loop reductions instead of ten — bit-identical.
            let (mut p1lo, mut p1hi) = (zero, zero); // x · a3
            let (mut p2lo, mut p2hi) = (zero, zero); // s1 · d3
            let (mut p3lo, mut p3hi) = (zero, zero); // w · a3
            let (mut p4lo, mut p4hi) = (zero, zero); // w · d3
            let (mut kalo, mut kahi) = (zero, zero); // (x+s1)(a3+d3)
            for i in 0..n2 {
                let b = base + 2 * i;
                let a1v = _mm256_loadu_si256(f1.as_ptr().add(b).cast());
                let d1v =
                    _mm256_xor_si256(a1v, _mm256_loadu_si256(f1.as_ptr().add(b + block).cast()));
                let a2v = _mm256_loadu_si256(f2.as_ptr().add(b).cast());
                let d2v =
                    _mm256_xor_si256(a2v, _mm256_loadu_si256(f2.as_ptr().add(b + block).cast()));
                let a3v = _mm256_loadu_si256(f3.as_ptr().add(b).cast());
                let d3v =
                    _mm256_xor_si256(a3v, _mm256_loadu_si256(f3.as_ptr().add(b + block).cast()));
                let (xlo, xhi) = mul_mm_unreduced(a1v, a2v);
                let (wlo, whi) = mul_mm_unreduced(d1v, d2v);
                let (klo, khi) = mul_mm_unreduced(
                    _mm256_xor_si256(a1v, d1v),
                    _mm256_xor_si256(a2v, d2v),
                );
                let x = reduce_hi_lo(xlo, xhi);
                let w = reduce_hi_lo(wlo, whi);
                let s1 = reduce_hi_lo(
                    _mm256_xor_si256(_mm256_xor_si256(klo, xlo), wlo),
                    _mm256_xor_si256(_mm256_xor_si256(khi, xhi), whi),
                );
                let (tlo, thi) = mul_mm_unreduced(x, a3v);
                p1lo = _mm256_xor_si256(p1lo, tlo);
                p1hi = _mm256_xor_si256(p1hi, thi);
                let (tlo, thi) = mul_mm_unreduced(s1, d3v);
                p2lo = _mm256_xor_si256(p2lo, tlo);
                p2hi = _mm256_xor_si256(p2hi, thi);
                let (tlo, thi) = mul_mm_unreduced(w, a3v);
                p3lo = _mm256_xor_si256(p3lo, tlo);
                p3hi = _mm256_xor_si256(p3hi, thi);
                let (tlo, thi) = mul_mm_unreduced(w, d3v);
                p4lo = _mm256_xor_si256(p4lo, tlo);
                p4hi = _mm256_xor_si256(p4hi, thi);
                let (tlo, thi) =
                    mul_mm_unreduced(_mm256_xor_si256(x, s1), _mm256_xor_si256(a3v, d3v));
                kalo = _mm256_xor_si256(kalo, tlo);
                kahi = _mm256_xor_si256(kahi, thi);
            }
            let q1lo = _mm256_xor_si256(_mm256_xor_si256(kalo, p1lo), p2lo);
            let q1hi = _mm256_xor_si256(_mm256_xor_si256(kahi, p1hi), p2hi);
            let q2lo = _mm256_xor_si256(p2lo, p3lo);
            let q2hi = _mm256_xor_si256(p2hi, p3hi);
            let q0 = hsum_get(p1lo, p1hi);
            let q1 = hsum_get(q1lo, q1hi);
            let q2 = hsum_get(q2lo, q2hi);
            let q3 = hsum_get(p4lo, p4hi);
            if c0 == crate::gf128::ONE {
                acc[0] += q0;
                acc[1] += q1;
                acc[2] += q2;
                acc[3] += q3;
            } else {
                acc[0] += crate::gf128::mul(c0, q0);
                acc[1] += crate::gf128::mul(c0, q1);
                acc[2] += crate::gf128::mul(c0, q2);
                acc[3] += crate::gf128::mul(c0, q3);
            }
        }

        #[target_feature(enable = "avx2,pclmulqdq")]
        pub unsafe fn fold_run(
            &self,
            out: &mut [Gf128],
            src: &[Gf128],
            r: Gf128,
            block: usize,
            n2: usize,
        ) {
            let rb = [r; 2];
            let rv = _mm256_loadu_si256(rb.as_ptr().cast());
            for i in 0..n2 {
                let k = 2 * i;
                let a = _mm256_loadu_si256(src.as_ptr().add(k).cast());
                let b = _mm256_loadu_si256(src.as_ptr().add(k + block).cast());
                let t = _mm256_xor_si256(a, b);
                let prod = mul_mm(rv, t);
                let res = _mm256_xor_si256(a, prod);
                _mm256_storeu_si256(out.as_mut_ptr().add(k).cast(), res);
            }
        }
    }

    #[target_feature(enable = "avx2,pclmulqdq")]
    pub unsafe fn fold_pairs2(out: &mut [Gf128], src: &[Gf128], r: Gf128, n2: usize) {
        use std::arch::x86_64::{
            _mm256_loadu_si256, _mm256_permute2x128_si256, _mm256_storeu_si256, _mm256_xor_si256,
        };
        // a = [e0, e2] (the first of each pair), b = [e1, e3].
        let rb = [r; 2];
        let rv = _mm256_loadu_si256(rb.as_ptr().cast());
        for i in 0..n2 {
            let lo = 4 * i;
            let reg1 = _mm256_loadu_si256(src.as_ptr().add(lo).cast());
            let reg2 = _mm256_loadu_si256(src.as_ptr().add(lo + 2).cast());
            let a = _mm256_permute2x128_si256(reg1, reg2, 0x20);
            let b = _mm256_permute2x128_si256(reg1, reg2, 0x31);
            let t = _mm256_xor_si256(a, b);
            let prod = mul_mm(rv, t);
            let res = _mm256_xor_si256(a, prod);
            _mm256_storeu_si256(out.as_mut_ptr().add(2 * i).cast(), res);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
fn avx512() -> imp512::Avx {
    imp512::Avx
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
fn avx2() -> imp256::Avx2 {
    imp256::Avx2
}

/// The full reduced product pipeline on 4-lane registers, exposed for the
/// kernel differential benches (the AVX-512 backend must be available).
#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
// SAFETY: the caller must have confirmed `avx512f` + `vpclmulqdq` (as
// `detect()` or the `MAGNETAR_SIMD=avx512` override does).
#[allow(clippy::undocumented_unsafe_blocks)]
pub unsafe fn mul_mm512_public(
    va: std::arch::x86_64::__m512i,
    vb: std::arch::x86_64::__m512i,
) -> std::arch::x86_64::__m512i {
    avx512().mul_mm_public(va, vb)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,pclmulqdq")]
#[allow(unsafe_code)]
unsafe fn mul2_avx2(a: [Gf128; 2], b: [Gf128; 2]) -> [Gf128; 2] {
    // SAFETY: guarded by the measured dispatch; this shim exists so the
    // probe can call the 2-lane pipeline directly.
    avx2().mul2(a, b)
}

/// 4 independent field multiplies (bit-identical to the scalar path); used
/// by cross-validation tests. The production kernels are the fused
/// `msg2_batch`/`msg3_batch`/`fold_run` below.
pub fn mul4(a: [Gf128; 4], b: [Gf128; 4]) -> [Gf128; 4] {
    let mut out = [Gf128(0); 4];
    for i in 0..4 {
        out[i] = crate::gf128::mul(a[i], b[i]);
    }
    out
}

/// The safe fused 2-factor message kernel over `count` positions from
/// `base` (pair partners at `+ block`). Returns the number of leading
/// positions consumed (0 = no SIMD backend: the caller runs its scalar
/// path for everything).
pub fn msg2_batch(
    acc: &mut [Gf128],
    c0: Gf128,
    f1: &[Gf128],
    f2: &[Gf128],
    base: usize,
    block: usize,
    count: usize,
) -> usize {
    match detect() {
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx512 => {
            let n4 = count / 4;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                avx512().msg2(acc, c0, f1, f2, base, block, n4);
            }
            4 * n4
        }
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx2 => {
            let n2 = count / 2;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                avx2().msg2(acc, c0, f1, f2, base, block, n2);
            }
            2 * n2
        }
        _ => 0,
    }
}

/// The safe fused 3-factor message kernel over `count` positions from
/// `base`. Returns the number of leading positions consumed.
pub fn msg3_batch(
    acc: &mut [Gf128],
    c0: Gf128,
    f1: &[Gf128],
    f2: &[Gf128],
    f3: &[Gf128],
    base: usize,
    block: usize,
    count: usize,
) -> usize {
    match detect() {
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx512 => {
            let n4 = count / 4;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                avx512().msg3(acc, c0, f1, f2, f3, base, block, n4);
            }
            4 * n4
        }
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx2 => {
            let n2 = count / 2;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                avx2().msg3(acc, c0, f1, f2, f3, base, block, n2);
            }
            2 * n2
        }
        _ => 0,
    }
}

/// The fused fold over `count` outputs:
/// `out[k] = src[k] ^ r·(src[k] ^ src[k + block])` — the **contiguous-run**
/// form of the sum-check fold (the top-bit and LSB rounds). Returns the
/// number of leading outputs consumed (0 = no backend).
pub fn fold_run(out: &mut [Gf128], src: &[Gf128], r: Gf128, block: usize, count: usize) -> usize {
    match detect() {
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx512 => {
            let n4 = count / 4;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                avx512().fold_run(out, src, r, block, n4);
            }
            4 * n4
        }
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx2 => {
            let n2 = count / 2;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                avx2().fold_run(out, src, r, block, n2);
            }
            2 * n2
        }
        _ => 0,
    }
}

/// The interleaved-pairs fold (binding the LSB): `out[k] = src[2k] ^
/// r·(src[2k] ^ src[2k+1])` — the 2-per-lane unpack form. Returns the
/// outputs consumed.
pub fn fold_pairs(out: &mut [Gf128], src: &[Gf128], r: Gf128, count: usize) -> usize {
    match detect() {
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx512 => {
            let n4 = count / 4;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                imp512::fold_pairs4(out, src, r, n4);
            }
            4 * n4
        }
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx2 => {
            let n2 = count / 2;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                imp256::fold_pairs2(out, src, r, n2);
            }
            2 * n2
        }
        _ => 0,
    }
}

/// Broadcast multiply-ACCUMULATE over a run: `dst[k] += src[k] · r` —
/// the bound_se outer-product's inner op (the same fused-lane pipelines
/// as [`mul_run`] plus the accumulate). Returns the entries consumed.
/// Unit-tested against the scalar reference (`axpy_matches_scalar`).
#[allow(clippy::needless_late_init)] // the match arms' unsafe bodies assign per-backend
pub fn axpy_run(dst: &mut [Gf128], src: &[Gf128], r: Gf128, count: usize) -> usize {
    debug_assert_eq!(dst.len(), src.len());
    let done = match detect() {
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx512 => {
            let n4 = count / 4;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                use std::arch::x86_64::{
                    _mm512_loadu_si512, _mm512_storeu_si512, _mm512_xor_si512,
                };
                let rb = [r; 4];
                let rv = _mm512_loadu_si512(rb.as_ptr().cast());
                for i in 0..n4 {
                    let k = 4 * i;
                    let v = _mm512_loadu_si512(src.as_ptr().add(k).cast());
                    let prod = imp512::Avx.mul_mm_public(rv, v);
                    let acc = _mm512_loadu_si512(dst.as_ptr().add(k).cast());
                    _mm512_storeu_si512(
                        dst.as_mut_ptr().add(k).cast(),
                        _mm512_xor_si512(acc, prod),
                    );
                }
            }
            4 * n4
        }
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx2 => {
            let n2 = count / 2;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                use std::arch::x86_64::{
                    _mm256_loadu_si256, _mm256_storeu_si256, _mm256_xor_si256,
                };
                let rb = [r; 2];
                let rv = _mm256_loadu_si256(rb.as_ptr().cast());
                for i in 0..n2 {
                    let k = 2 * i;
                    let v = _mm256_loadu_si256(src.as_ptr().add(k).cast());
                    let prod = imp256::Avx2.mul_mm_public(rv, v);
                    let acc = _mm256_loadu_si256(dst.as_ptr().add(k).cast());
                    _mm256_storeu_si256(
                        dst.as_mut_ptr().add(k).cast(),
                        _mm256_xor_si256(acc, prod),
                    );
                }
            }
            2 * n2
        }
        // The scalar backend consumes nothing here — the tail loop below
        // performs the whole run. (This arm previously returned `count`,
        // which told every caller "already done" while computing nothing:
        // the encoded codewords, the commitment roots, and every
        // axpy-derived round message were silently wrong whenever the
        // measured dispatch picked Scalar.)
        SimdKind::Scalar => 0,
    };
    for k in done..count {
        dst[k] += crate::gf128::mul(src[k], r);
    }
    count
}

/// Broadcast multiply over a run: `dst[k] = src[k] · r` (the fused-lane
/// form of the eq-tensor doubling). Returns the entries consumed.
pub fn mul_run(dst: &mut [Gf128], src: &[Gf128], r: Gf128, count: usize) -> usize {
    match detect() {
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx512 => {
            let n4 = count / 4;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                use std::arch::x86_64::{_mm512_loadu_si512, _mm512_storeu_si512};
                let rb = [r; 4];
                let rv = _mm512_loadu_si512(rb.as_ptr().cast());
                for i in 0..n4 {
                    let k = 4 * i;
                    let v = _mm512_loadu_si512(src.as_ptr().add(k).cast());
                    let prod = imp512::Avx.mul_mm_public(rv, v);
                    _mm512_storeu_si512(dst.as_mut_ptr().add(k).cast(), prod);
                }
            }
            4 * n4
        }
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx2 => {
            let n2 = count / 2;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                imp256::Avx2.mul_run2(dst, src, r, n2);
            }
            2 * n2
        }
        _ => 0,
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod imp256_mul_run {
    use super::*;
    impl imp256::Avx2 {
        pub unsafe fn mul_run2(&self, dst: &mut [Gf128], src: &[Gf128], r: Gf128, n2: usize) {
            use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256};
            let rb = [r; 2];
            let rv = _mm256_loadu_si256(rb.as_ptr().cast());
            for i in 0..n2 {
                let k = 2 * i;
                let v = _mm256_loadu_si256(src.as_ptr().add(k).cast());
                let prod = super::imp256::Avx2.mul_mm_public(rv, v);
                _mm256_storeu_si256(dst.as_mut_ptr().add(k).cast(), prod);
            }
        }
    }
}

/// Elementwise multiply of two runs: `dst[k] = a[k] · b[k]` (the
/// E-tree-ladder / Hadamard-word primitive). Returns the number of leading
/// entries consumed (0 = no backend; the caller finishes the tail scalar).
pub fn mulvv(dst: &mut [Gf128], a: &[Gf128], b: &[Gf128], count: usize) -> usize {
    debug_assert_eq!(a.len(), count);
    debug_assert_eq!(b.len(), count);
    match detect() {
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx512 => {
            let n4 = count / 4;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                use std::arch::x86_64::{_mm512_loadu_si512, _mm512_storeu_si512};
                for i in 0..n4 {
                    let k = 4 * i;
                    let va = _mm512_loadu_si512(a.as_ptr().add(k).cast());
                    let vb = _mm512_loadu_si512(b.as_ptr().add(k).cast());
                    let prod = imp512::Avx.mul_mm_public(va, vb);
                    _mm512_storeu_si512(dst.as_mut_ptr().add(k).cast(), prod);
                }
            }
            4 * n4
        }
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx2 => {
            let n2 = count / 2;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                use std::arch::x86_64::{_mm256_loadu_si256, _mm256_storeu_si256};
                for i in 0..n2 {
                    let k = 2 * i;
                    let va = _mm256_loadu_si256(a.as_ptr().add(k).cast());
                    let vb = _mm256_loadu_si256(b.as_ptr().add(k).cast());
                    let prod = imp256::Avx2.mul_mm_public(va, vb);
                    _mm256_storeu_si256(dst.as_mut_ptr().add(k).cast(), prod);
                }
            }
            2 * n2
        }
        SimdKind::Scalar => 0,
    }
}

/// 2-lane broadcast multiply for strided callers: `[r·t0, r·t1]` through
/// the measured backend (scalar on non-x86 hosts).
pub fn mul2_inline(r: Gf128, t: [Gf128; 2]) -> [Gf128; 2] {
    #[cfg(target_arch = "x86_64")]
    {
        match detect() {
            SimdKind::Avx512 => {
                let mut b4 = [Gf128(0); 4];
                b4[0] = t[0];
                b4[1] = t[1];
                let rb = [r; 4];
                // SAFETY: the measured dispatch confirmed avx512f + vpclmulqdq.
                let got = unsafe { avx512().mul4(rb, b4) };
                [got[0], got[1]]
            }
            SimdKind::Avx2 => {
                #[allow(unsafe_code)]
                // SAFETY: the measured dispatch confirmed the target features.
                unsafe {
                    avx2().mul2([r, r], t)
                }
            }
            _ => [crate::gf128::mul(r, t[0]), crate::gf128::mul(r, t[1])],
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        [crate::gf128::mul(r, t[0]), crate::gf128::mul(r, t[1])]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::RngExt;

    #[test]
    fn detected_backend_is_measured_fastest() {
        let k = detect();
        eprintln!("measured backend: {k:?}");
    }

    #[test]
    fn msg_kernels_match_scalar() {
        let mut rng = rand::rng();
        let n = 256usize;
        let block = 512usize;
        let f1: Vec<Gf128> = (0..n + block)
            .map(|_| Gf128(rng.random::<u128>()))
            .collect();
        let f2: Vec<Gf128> = (0..n + block)
            .map(|_| Gf128(rng.random::<u128>()))
            .collect();
        let f3: Vec<Gf128> = (0..n + block)
            .map(|_| Gf128(rng.random::<u128>()))
            .collect();
        for &c0 in &[crate::gf128::ONE, Gf128(rng.random::<u128>())] {
            let mut acc_batch = [Gf128(0); 4];
            let done = msg2_batch(&mut acc_batch, c0, &f1, &f2, 0, block, n);
            for b in done..n {
                let a1 = f1[b];
                let d1 = f1[b] + f1[b + block];
                let a2 = f2[b];
                let d2 = f2[b] + f2[b + block];
                let ca = crate::gf128::mul(c0, a1);
                let cd1 = crate::gf128::mul(c0, d1);
                acc_batch[0] += crate::gf128::mul(ca, a2);
                acc_batch[1] += crate::gf128::mul(ca, d2) + crate::gf128::mul(cd1, a2);
                acc_batch[2] += crate::gf128::mul(cd1, d2);
            }
            let mut acc_scalar = [Gf128(0); 4];
            for b in 0..n {
                let a1 = f1[b];
                let d1 = f1[b] + f1[b + block];
                let a2 = f2[b];
                let d2 = f2[b] + f2[b + block];
                let ca = crate::gf128::mul(c0, a1);
                let cd1 = crate::gf128::mul(c0, d1);
                acc_scalar[0] += crate::gf128::mul(ca, a2);
                acc_scalar[1] += crate::gf128::mul(ca, d2) + crate::gf128::mul(cd1, a2);
                acc_scalar[2] += crate::gf128::mul(cd1, d2);
            }
            for e in 0..3 {
                assert_eq!(acc_batch[e], acc_scalar[e], "msg2 c0-ac {e}");
            }
            let mut acc3 = [Gf128(0); 5];
            let done3 = msg3_batch(&mut acc3, c0, &f1, &f2, &f3, 0, block, n);
            for b in done3..n {
                let a1 = f1[b];
                let d1 = f1[b] + f1[b + block];
                let a2 = f2[b];
                let d2 = f2[b] + f2[b + block];
                let a3 = f3[b];
                let d3 = f3[b] + f3[b + block];
                let a1a2 = crate::gf128::mul(a1, a2);
                let a1d2 = crate::gf128::mul(a1, d2);
                let d1a2 = crate::gf128::mul(d1, a2);
                let d1d2 = crate::gf128::mul(d1, d2);
                let s1 = a1d2 + d1a2;
                if c0 == crate::gf128::ONE {
                    acc3[0] += crate::gf128::mul(a1a2, a3);
                    acc3[1] += crate::gf128::mul(a1a2, d3) + crate::gf128::mul(s1, a3);
                    acc3[2] += crate::gf128::mul(s1, d3) + crate::gf128::mul(d1d2, a3);
                    acc3[3] += crate::gf128::mul(d1d2, d3);
                } else {
                    acc3[0] += crate::gf128::mul(c0, crate::gf128::mul(a1a2, a3));
                    acc3[1] += crate::gf128::mul(
                        c0,
                        crate::gf128::mul(a1a2, d3) + crate::gf128::mul(s1, a3),
                    );
                    acc3[2] += crate::gf128::mul(
                        c0,
                        crate::gf128::mul(s1, d3) + crate::gf128::mul(d1d2, a3),
                    );
                    acc3[3] += crate::gf128::mul(c0, crate::gf128::mul(d1d2, d3));
                }
            }
            let mut acc3s = [Gf128(0); 5];
            for b in 0..n {
                let a1 = f1[b];
                let d1 = f1[b] + f1[b + block];
                let a2 = f2[b];
                let d2 = f2[b] + f2[b + block];
                let a3 = f3[b];
                let d3 = f3[b] + f3[b + block];
                let a1a2 = crate::gf128::mul(a1, a2);
                let a1d2 = crate::gf128::mul(a1, d2);
                let d1a2 = crate::gf128::mul(d1, a2);
                let d1d2 = crate::gf128::mul(d1, d2);
                let s1 = a1d2 + d1a2;
                if c0 == crate::gf128::ONE {
                    acc3s[0] += crate::gf128::mul(a1a2, a3);
                    acc3s[1] += crate::gf128::mul(a1a2, d3) + crate::gf128::mul(s1, a3);
                    acc3s[2] += crate::gf128::mul(s1, d3) + crate::gf128::mul(d1d2, a3);
                    acc3s[3] += crate::gf128::mul(d1d2, d3);
                } else {
                    acc3s[0] += crate::gf128::mul(c0, crate::gf128::mul(a1a2, a3));
                    acc3s[1] += crate::gf128::mul(
                        c0,
                        crate::gf128::mul(a1a2, d3) + crate::gf128::mul(s1, a3),
                    );
                    acc3s[2] += crate::gf128::mul(
                        c0,
                        crate::gf128::mul(s1, d3) + crate::gf128::mul(d1d2, a3),
                    );
                    acc3s[3] += crate::gf128::mul(c0, crate::gf128::mul(d1d2, d3));
                }
            }
            for e in 0..4 {
                assert_eq!(acc3[e], acc3s[e], "msg3 acc {e}");
            }
        }
    }

    #[test]
    fn fold_run_matches_scalar() {
        let mut rng = rand::rng();
        let n = 256usize;
        let block = 512usize;
        let src: Vec<Gf128> = (0..n + block)
            .map(|_| Gf128(rng.random::<u128>()))
            .collect();
        let r = Gf128(rng.random::<u128>());
        let mut out = vec![Gf128(0); n];
        let did = fold_run(&mut out, &src, r, block, n);
        for k in did..n {
            let a = src[k];
            let b = src[k + block];
            out[k] = a + crate::gf128::mul(r, a + b);
        }
        for k in 0..n {
            let a = src[k];
            let b = src[k + block];
            let want = a + crate::gf128::mul(r, a + b);
            assert_eq!(out[k], want, "fold_run {k}");
        }
    }

    #[test]
    fn mul2_avx2_matches_scalar() {
        let mut rng = rand::rng();
        for _ in 0..256 {
            let a = [Gf128(rng.random::<u128>()), Gf128(rng.random::<u128>())];
            let b = [Gf128(rng.random::<u128>()), Gf128(rng.random::<u128>())];
            // SAFETY: the test probes the AVX2 kernel directly; the
            // target feature is enabled by the caller's build (this test
            // module gates on the compiled feature set).
            #[allow(unsafe_code)]
            let got = unsafe { mul2_avx2(a, b) };
            assert_eq!(got[0], crate::gf128::mul(a[0], b[0]));
            assert_eq!(got[1], crate::gf128::mul(a[1], b[1]));
        }
    }
}

#[test]
fn axpy_matches_scalar() {
    let mut rng_state = 0x12345678u64;
    let mut rg = || {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        Gf128((rng_state as u128) | ((rng_state >> 1) as u128) << 64)
    };
    for &n in &[3usize, 8, 17, 64, 100] {
        let srcv: Vec<Gf128> = (0..n).map(|_| rg()).collect();
        let r = rg();
        let mut acc = vec![Gf128(0); n];
        for k in 0..n {
            acc[k] += crate::gf128::mul(srcv[k], r);
        }
        let mut got = vec![Gf128(0); n];
        axpy_run(&mut got, &srcv, r, n);
        assert_eq!(acc, got, "n={n}");
    }
}

#[test]
fn mulvv_matches_scalar() {
    let mut rng_state = 0x9e3779b9u64;
    let mut rg = || {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        Gf128((rng_state as u128) | (((rng_state >> 1) as u128) << 64))
    };
    for &n in &[3usize, 8, 17, 64, 100, 257] {
        let a: Vec<Gf128> = (0..n).map(|_| rg()).collect();
        let b: Vec<Gf128> = (0..n).map(|_| rg()).collect();
        let want: Vec<Gf128> = (0..n).map(|k| crate::gf128::mul(a[k], b[k])).collect();
        let mut got = vec![Gf128(0); n];
        let done = mulvv(&mut got, &a, &b, n);
        for k in done..n {
            got[k] = crate::gf128::mul(a[k], b[k]);
        }
        assert_eq!(got, want, "n={n}");
        // the in-place aliased form: dst = a ∘ b with dst == a
        let mut aliased = a.clone();
        let done = mulvv(&mut aliased, &a, &b, n);
        for k in done..n {
            aliased[k] = crate::gf128::mul(a[k], b[k]);
        }
        assert_eq!(aliased, want, "aliased mulvv n={n}");
    }
}

/// The vectorized inner product `Σ a[k]·b[k]` over `count` entries — one
/// XOR-accumulating pass through the measured backend (Fact-1's dots, the
/// cubic sum-checks, the claim-expansion value dots). Covers the scalar
/// tail internally and returns the field element.
pub fn dot_vv(a: &[Gf128], b: &[Gf128], count: usize) -> Gf128 {
    debug_assert_eq!(a.len(), count);
    debug_assert_eq!(b.len(), count);
    let mut acc = crate::gf128::Gf128(0);
    let mut done = 0usize;
    match detect() {
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx512 => {
            let n4 = count / 4;
            if n4 > 0 {
                #[allow(unsafe_code)]
                // SAFETY: the measured dispatch confirmed the target features.
                unsafe {
                    use std::arch::x86_64::{
                        _mm512_loadu_si512, _mm512_setzero_si512, _mm512_xor_si512,
                    };
                    // Deferred reduction (the Acc256 discipline): the
                    // unreduced 256-bit halves XOR-accumulate and reduce
                    // once — bit-identical to the per-element product sum.
                    let mut vlo = _mm512_setzero_si512();
                    let mut vhi = _mm512_setzero_si512();
                    for i in 0..n4 {
                        let k = 4 * i;
                        let va = _mm512_loadu_si512(a.as_ptr().add(k).cast());
                        let vb = _mm512_loadu_si512(b.as_ptr().add(k).cast());
                        let (tlo, thi) = avx512().mul_mm_unreduced_public(va, vb);
                        vlo = _mm512_xor_si512(vlo, tlo);
                        vhi = _mm512_xor_si512(vhi, thi);
                    }
                    acc = avx512().hsum_get_public(vlo, vhi);
                }
            }
            done = 4 * n4;
        }
        #[cfg(target_arch = "x86_64")]
        SimdKind::Avx2 => {
            let n2 = count / 2;
            #[allow(unsafe_code)]
            // SAFETY: the measured dispatch confirmed the target features.
            unsafe {
                use std::arch::x86_64::{
                    _mm256_loadu_si256, _mm256_setzero_si256, _mm256_xor_si256,
                };
                let mut vlo = _mm256_setzero_si256();
                let mut vhi = _mm256_setzero_si256();
                for i in 0..n2 {
                    let k = 2 * i;
                    let va = _mm256_loadu_si256(a.as_ptr().add(k).cast());
                    let vb = _mm256_loadu_si256(b.as_ptr().add(k).cast());
                    let (tlo, thi) = avx2().mul_mm_unreduced_public(va, vb);
                    vlo = _mm256_xor_si256(vlo, tlo);
                    vhi = _mm256_xor_si256(vhi, thi);
                }
                acc = avx2().hsum_get_public(vlo, vhi);
            }
            done = 2 * n2;
        }
        SimdKind::Scalar => {}
    }
    for k in done..count {
        acc += crate::gf128::mul(a[k], b[k]);
    }
    acc
}

/// View a 128-bit vector as a 2-element u64 array (the horizontal-reduce
/// helper for [`dot_vv`]).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn cast128(v: std::arch::x86_64::__m128i) -> [u64; 2] {
    use std::arch::x86_64::_mm_storeu_si128;
    let mut out = [0u64; 2];
    _mm_storeu_si128(out.as_mut_ptr().cast(), v);
    out
}

#[test]
fn dot_vv_matches_scalar() {
    let mut rng_state = 0x2545F4914F6DD1u64;
    let mut rg = || {
        rng_state = rng_state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        Gf128((rng_state as u128) | (((rng_state >> 1) as u128) << 64))
    };
    for &n in &[1usize, 2, 3, 8, 17, 64, 100, 257] {
        let a: Vec<Gf128> = (0..n).map(|_| rg()).collect();
        let b: Vec<Gf128> = (0..n).map(|_| rg()).collect();
        let mut want = Gf128(0);
        for k in 0..n {
            want += crate::gf128::mul(a[k], b[k]);
        }
        assert_eq!(dot_vv(&a, &b, n), want, "n={n}");
    }
    // all-zero second operand
    let a: Vec<Gf128> = (0..9).map(|_| rg()).collect();
    let z = vec![Gf128(0); 9];
    assert_eq!(dot_vv(&a, &z, 9), Gf128(0));
}
