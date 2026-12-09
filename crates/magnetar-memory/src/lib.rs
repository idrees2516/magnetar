//! # magnetar-memory
//!
//! BinaryTwist and BinaryShout (paper §4.4): Twist and Shout instantiated
//! over binary fields, with the **mirror one-hotness check** of Hotwire
//! (Dao–Thaler–Wambsgans, ePrint 2026/3226, §4, Lemma 4.1) — the batched
//! form (§4.2, Lemma 4.2) that checks every component at once.
//!
//! ## Shared address representation
//!
//! `K = 2^a` cells, `T = 2^n` cycles, `d | a` address components
//! `ra_i: {0,1}^{a/d} × {0,1}^n → B`. The layout is row-major: the address
//! part occupies the **low** `a/d` bits, the cycle part the **high** `n`
//! bits. The full address on Boolean points is the product
//! `ra(k, j) = Π_i ra_i(k^{(i)}, j)`, and because both sides are multilinear
//! over the joint space, the identity extends to all points:
//! `r̂a(r_k, r_j) = Π_i r̂ai(r_k^{(i)}, r_j)` — this is *address
//! virtualization* (no separate sum-check needed).
//!
//! ## Mirror one-hotness (Hotwire Lemma 4.1)
//!
//! A one-hot vector `1_y ∈ F^{2^w}` has multilinear extension
//! `eq(y, ·)`, whose factors swap under `X ↦ 1−X`; hence
//! `ẽ(X)·ẽ(1−X) = π_w(X) = Π_h X_h(1−X_h)` whatever `y` is, and unique
//! factorization makes this identity *characteristic* of `±1_y`. In
//! characteristic two signs vanish and the identity alone pins `e = 1_y`:
//! it rejects the all-zero vector automatically (product `0 ≠ π_w(r)` for
//! random `r`), so no separate Hamming-weight (sum-to-one) argument is
//! needed — the Δ* collision check *plus* the sum-to-one check it replaces
//! both collapse into it.
//!
//! Per component the check samples a mirror point `r`, sets
//! `r̄_h = 1 + r_h`, and proves (one degree-3 sum-check over the cycles,
//! `Σ_j eq(ρ, j)·Â(r, j)·Â(r̄, j) = π_w(r)`) — against Δ*'s degree-4
//! sum-check this drops the round message from 5 to 4 field elements,
//! the point-degree from `3w` to `2w`, the per-position kernel cost from
//! ~12 to ~7 CLMULs, and the resampling loop (`c_h = 1+r_h+r_h² = 0`)
//! entirely: `r̄` is always defined.
//!
//! ## Batched across components (Hotwire Lemma 4.2)
//!
//! All `Q` components of one instance share a single degree-3 sum-check
//! over the cycle cube, separated by random coefficients `α_q`:
//! `Σ_j eq(ρ, j)·Σ_q α_q·Â_q(r_q, j)·Â_q(r̄_q, j) = Σ_q α_q·π_{w_q}(r_q)`.
//! The distinct `α_q` keep component defects from cancelling, and the
//! shared rounds save `Q−1` sum-checks of transcript traffic.
//!
//! ## BinaryShout (read-only)
//!
//! The Φ-combination check (α₀ sum-forcing included) over the address
//! space, exactly as §4.4: one identity checks every address-bit and value
//! claim at once, and forces `Σ_k ra(k, j) = 1`, which with the mirror
//! check gives Hamming weight exactly one.
//!
//! ## BinaryTwist (mutable, p reads + one write)
//!
//! The three identities of §4.4: reconstruction
//! `V̂al = M̂₀ + Σ_{j'} LT(j',j)·ŵfa·Înc`, read values
//! `r̂v_s = Σ_k r̂a_s·V̂al`, and write value
//! `ŵv = Σ_k ŵfa·(V̂al + Înc)`. The identities are homogeneous, but the
//! mirror check is not — an all-zero address component fails it directly
//! (`0 ≠ π_w(r)`), so the separate sum-to-one argument the Δ*-based
//! BinaryTwist needed is gone. The sum-checks run over the joint
//! (address, value-bit, cycle) spaces as in the paper.
//!
//! Implementation note: the prover materializes the `Val` history
//! incrementally (`O(K·L·T)` time, same as the paper's prover work; the
//! paper's production prover would stream it — a space tradeoff only, the
//! protocol and verifier are identical).

#![forbid(unsafe_code)]
// Proof-system style: loops indexed over Boolean-cube coordinates and
// multi-input reductions are the domain's normal shape.
#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]

pub mod claims;
pub mod cross_step;
pub mod discharge;
pub mod final_state;
pub mod linear;
pub mod shout;
pub mod twist;

pub use claims::{PcsPoint, SelectorPcsClaims, ShoutPcsClaims, TwistPcsClaims};
pub use cross_step::{
    prove_cross_step, verify_cross_step, CrossStepClaims, CrossStepProof, CrossStepSpec,
};
pub use discharge::{
    prove_bus_shout, prove_psi_claim, prove_selector_shout, verify_bus_shout, verify_psi_claim,
    verify_selector_shout, BusShoutProof, BusShoutSpec, PsiProof, SelectorCheckSpec,
    SelectorShoutProof, SelectorShoutSpec,
};
pub use final_state::{
    prove_final_state, verify_final_state, FinalStateClaims, FinalStateInstance, FinalStateProof,
};
pub use shout::{prove_shout, verify_shout, ShoutInstance, ShoutProof};
pub use twist::{prove_twist, verify_twist, TwistInstance, TwistProof, TwistWitness};

use magnetar_field::Gf128;

/// One address component: a bit table `A: {0,1}^{a/d} × {0,1}^n → B`
/// (row-major: address low bits, cycle high bits), stored as `K`-embedded
/// values.
#[derive(Clone, Debug)]
pub struct AddressComponent {
    /// `a/d` address variables.
    pub addr_vars: usize,
    /// `n` cycle variables.
    pub cycle_vars: usize,
    /// `2^{a/d + n}` bit values (0/1 in K).
    pub table: Vec<Gf128>,
}

impl AddressComponent {
    pub fn from_bits(addr_vars: usize, cycle_vars: usize, bits: &[bool]) -> Self {
        debug_assert_eq!(bits.len(), 1 << (addr_vars + cycle_vars));
        AddressComponent {
            addr_vars,
            cycle_vars,
            table: bits.iter().map(|&b| Gf128(b as u128)).collect(),
        }
    }

    /// Row-major index: address part low, cycle part high.
    #[inline]
    pub fn index_with(&self, addr: usize, cycle: usize) -> usize {
        addr | (cycle << self.addr_vars)
    }

    /// The sparse row evaluation: `Â(r, j)` per cycle from the
    /// per-cycle address trace — `O(T·addr_vars)` products, not the dense
    /// `O(2^ad·T)` table dot (the component is one-hot per cycle).
    pub fn row_at_sparse(&self, r: &[Gf128], addr: &[usize]) -> Vec<Gf128> {
        debug_assert_eq!(r.len(), self.addr_vars);
        debug_assert_eq!(addr.len(), 1usize << self.cycle_vars);
        addr.iter()
            .map(|&a| {
                let mut acc = magnetar_field::ONE;
                for (b, &rb) in r.iter().enumerate() {
                    acc = magnetar_field::mul(
                        acc,
                        magnetar_field::ONE + rb + Gf128(((a >> b) & 1) as u128),
                    );
                }
                acc
            })
            .collect()
    }

    /// The sparse column evaluation: `G(k) = Âi(k, r_cycle)` — a T-scan
    /// bucketed by the per-cycle address, not the dense table dot.
    pub fn column_at_sparse(&self, r_cycle: &[Gf128], addr: &[usize]) -> Vec<Gf128> {
        debug_assert_eq!(r_cycle.len(), self.cycle_vars);
        let eq = magnetar_field::EqBits::build(r_cycle).values;
        let mut col = vec![magnetar_field::ZERO; 1usize << self.addr_vars];
        for (j, &a) in addr.iter().enumerate() {
            col[a] += eq[j];
        }
        col
    }

    /// The sparse full-point evaluation `Â(r_addr, r_cycle)` from the
    /// per-cycle address trace — `O(T·addr_vars)`.
    pub fn eval_at_sparse(&self, r_addr: &[Gf128], r_cycle: &[Gf128], addr: &[usize]) -> Gf128 {
        let row = self.row_at_sparse(r_addr, addr);
        magnetar_field::eval_mle(&row, r_cycle)
    }

    /// The row table `R(j) = Â(r, j)` — the component's MLE with the
    /// address coordinates fixed at `r`.
    pub fn row_at(&self, r: &[Gf128]) -> Vec<Gf128> {
        debug_assert_eq!(r.len(), self.addr_vars);
        // eq(r, addr) table over the address cube, then weighted sum per cycle.
        let eq = magnetar_field::EqBits::build(r).values;
        let mut row = vec![magnetar_field::ZERO; 1 << self.cycle_vars];
        for cycle in 0..(1usize << self.cycle_vars) {
            let mut acc = magnetar_field::ZERO;
            for addr in 0..(1usize << self.addr_vars) {
                acc += magnetar_field::mul(eq[addr], self.table[self.index_with(addr, cycle)]);
            }
            row[cycle] = acc;
        }
        row
    }

    /// The column table `G(k) = Âi(k, r_cycle)` — the component's MLE with
    /// the cycle coordinates fixed at `r_cycle`.
    pub fn column_at(&self, r_cycle: &[Gf128]) -> Vec<Gf128> {
        debug_assert_eq!(r_cycle.len(), self.cycle_vars);
        let eq = magnetar_field::EqBits::build(r_cycle).values;
        let mut col = vec![magnetar_field::ZERO; 1 << self.addr_vars];
        for addr in 0..(1usize << self.addr_vars) {
            let mut acc = magnetar_field::ZERO;
            for cycle in 0..(1usize << self.cycle_vars) {
                acc += magnetar_field::mul(eq[cycle], self.table[self.index_with(addr, cycle)]);
            }
            col[addr] = acc;
        }
        col
    }

    /// Full MLE evaluation at (r_addr, r_cycle).
    pub fn eval_at(&self, r_addr: &[Gf128], r_cycle: &[Gf128]) -> Gf128 {
        let col = self.column_at(r_cycle);
        magnetar_field::eval_mle(&col, r_addr)
    }
}

/// The batched mirror one-hotness proof for `Q ≥ 1` components
/// (Hotwire §4, Lemmas 4.1–4.2): one degree-3 sum-check over the cycle
/// cube proving
/// `Σ_j eq(ρ, j)·Σ_q α_q·Â_q(r_q, j)·Â_q(r̄_q, j) = Σ_q α_q·π_{w_q}(r_q)`.
///
/// Per component `q` the mirror point `r_q` is sampled from the
/// transcript and `r̄_q = 1 + r_q` derived (no resampling, no inversion:
/// the identity holds at every point on honest rows, which is exactly what
/// makes the Frobenius-refined Δ* points and their `c_h = 0` degenerate
/// case unnecessary). The claim is nonzero — `π_w(r) = Π_h r_h(1+r_h)` —
/// so an all-zero component fails outright (the Δ*-based check was
/// homogeneous and needed the separate sum-to-one argument).
///
/// Outputs the per-component evaluation claims on `Â_q` at
/// `(r_q, r*)` and `(r̄_q, r*)`, which the caller sends to the commitment
/// layer (they are component claims).
#[derive(Clone, Debug)]
pub struct OneHotProof {
    /// The sampled mirror points `r_q`, one per component (public: the
    /// verifier recomputes them from the transcript and checks equality).
    pub r: Vec<Vec<Gf128>>,
    /// Sum-check round messages (degree 3: eq × R × R̄ — 4 coefficients
    /// per round, against Δ*'s 5).
    pub rounds: Vec<Vec<Gf128>>,
    /// Claimed `Â_q(r_q, r*)` per component, in component order.
    pub v_at_r: Vec<Gf128>,
    /// Claimed `Â_q(r̄_q, r*)` per component, in component order.
    pub v_at_rbar: Vec<Gf128>,
}

/// The mirror point of `r`: `r̄_h = 1 + r_h` (characteristic two).
#[inline]
pub fn mirror_point(r: &[Gf128]) -> Vec<Gf128> {
    r.iter().map(|&x| x + magnetar_field::ONE).collect()
}

/// The mirror constant `π_w(r) = Π_h r_h·(1 + r_h)` — the product the
/// one-hot identity forces. Zero only if some `r_h ∈ {0, 1}`, i.e. with
/// probability `w·2^{-127}` for a uniform point over `GF(2^128)`.
#[inline]
pub fn mirror_pi(r: &[Gf128]) -> Gf128 {
    use magnetar_field::{mul, ONE};
    r.iter().fold(ONE, |acc, &x| mul(acc, mul(x, x + ONE)))
}

/// Sample the batched mirror points `(r_0, …, r_{Q−1})` and batching
/// coefficients `(α_0, …, α_{Q−1})` from the transcript, in the protocol's
/// fixed order. Deterministic, no rejection sampling — the mirror identity
/// needs no `c_h = 1 + r_h + r_h² ≠ 0` side condition.
pub fn sample_mirror_points(
    t: &mut magnetar_hash::Transcript,
    widths: &[usize],
    label: &str,
) -> (Vec<Vec<Gf128>>, Vec<Gf128>) {
    let r: Vec<Vec<Gf128>> = widths
        .iter()
        .enumerate()
        .map(|(q, &w)| t.challenge_field_vec(&format!("{label}-r-{q}"), w))
        .collect();
    let alphas: Vec<Gf128> = (0..widths.len())
        .map(|q| t.challenge_field(&format!("{label}-alpha-{q}")))
        .collect();
    (r, alphas)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rg(rng: &mut impl rand::Rng) -> Gf128 {
        Gf128(rand::RngExt::random::<u128>(rng))
    }

    #[test]
    fn row_and_column_folds() {
        use rand::RngExt;
        let mut rng = rand::rng();
        let (av, cv) = (3usize, 4usize);
        let bits: Vec<bool> = (0..(1 << (av + cv)))
            .map(|_| rng.random::<bool>())
            .collect();
        let comp = AddressComponent::from_bits(av, cv, &bits);
        let r: Vec<Gf128> = (0..av).map(|_| rg(&mut rng)).collect();
        let rc: Vec<Gf128> = (0..cv).map(|_| rg(&mut rng)).collect();
        // row_at(r)[j] must equal the MLE at (r, j_boolean).
        let row = comp.row_at(&r);
        for j in 0..(1usize << cv) {
            let mut point = r.clone();
            for b in 0..cv {
                point.push(Gf128(((j >> b) & 1) as u128));
            }
            assert_eq!(
                row[j],
                magnetar_field::eval_mle(&comp.table, &point),
                "j={j}"
            );
        }
        let col = comp.column_at(&rc);
        for k in 0..(1usize << av) {
            let mut point: Vec<Gf128> = (0..av).map(|b| Gf128(((k >> b) & 1) as u128)).collect();
            point.extend_from_slice(&rc);
            assert_eq!(
                col[k],
                magnetar_field::eval_mle(&comp.table, &point),
                "k={k}"
            );
        }
        assert_eq!(
            comp.eval_at(&r, &rc),
            magnetar_field::eval_mle(&comp.table, &[r.clone(), rc.clone()].concat())
        );
    }
}
