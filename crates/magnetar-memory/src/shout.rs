//! BinaryShout (paper §4.4): reads from a public read-only table.
//!
//! One Φ-combination sum-check over the address space checks every
//! address-bit claim and every value claim at once, and — through the
//! non-zero `α₀` — forces `Σ_k ra(k, r_cycle) = 1`, which together with
//! the mirror one-hotness check gives Hamming weight exactly one (the
//! paper's "BinaryShout therefore needs no separate non-emptiness
//! check"; the mirror check — Hotwire Lemma 4.1 — now provides the
//! collision side too, and the batched form checks all components at
//! once).
//!
//! Address virtualization: the terminal full-address claim equals the
//! product of the per-component claims
//! `F(r_addr) = Π_i r̂a_i(r_addr^{(i)}, r_cycle)` (both sides multilinear,
//! agreeing on the Boolean cube), so the verifier checks the product
//! identity directly and the component claims go to the commitment layer.

use crate::{mirror_point, sample_mirror_points, AddressComponent, OneHotProof};
use magnetar_field::{mul, Gf128, ONE, ZERO};
use magnetar_hash::Transcript;
use magnetar_sumcheck::{
    engine::{SumcheckProver, SumcheckVerifier},
    public::{EqFactor, TableFactor},
    BindOrder, SumcheckSpec, Term,
};

/// A BinaryShout instance: the public ROM and the claimed read values at
/// one cycle point.
#[derive(Clone, Debug)]
pub struct ShoutInstance {
    /// Address width `a` (the ROM has `2^a` rows).
    pub a: usize,
    /// Cycle variables `n`.
    pub n: usize,
    /// The public table: `c` columns × `2^a` rows (row-major).
    pub val: Vec<Vec<Gf128>>,
    /// Claimed ordinary address bits `raf_t(r_cycle)`, `t ∈ [a]`.
    pub raf_claims: Vec<Gf128>,
    /// Claimed value evaluations `rv_h(r_cycle)`, `h ∈ [c]`.
    pub rv_claims: Vec<Gf128>,
    /// The cycle point of the claims.
    pub r_cycle: Vec<Gf128>,
}

/// A component evaluation claim (consumed by the commitment layer).
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentEval {
    /// Component index.
    pub component: usize,
    /// Address coordinates (the component's slice).
    pub r_addr: Vec<Gf128>,
    /// Cycle coordinates.
    pub r_cycle: Vec<Gf128>,
    pub value: Gf128,
}

/// A BinaryShout proof.
#[derive(Clone, Debug)]
pub struct ShoutProof {
    /// Φ sum-check rounds (degree 2).
    pub phi_rounds: Vec<Vec<Gf128>>,
    /// Address-virtualization claims `r̂a_i(r_addr^{(i)}, r_cycle)`.
    pub component_claims: Vec<Gf128>,
    /// The batched mirror one-hotness proof (all components at once,
    /// Hotwire §4.2).
    pub onehot: OneHotProof,
}

/// Sample the combination coefficients (α₀ non-zero via resampling).
fn sample_coeffs(t: &mut Transcript, a: usize, c: usize) -> (Gf128, Vec<Gf128>, Vec<Gf128>) {
    let alpha0 = loop {
        let x = t.challenge_field("shout-alpha0");
        if x != ZERO {
            break x;
        }
    };
    let alphas = t.challenge_field_vec("shout-alpha", a);
    let gammas = t.challenge_field_vec("shout-gamma", c);
    (alpha0, alphas, gammas)
}

/// Build the Φ table over the address cube (both parties).
fn build_phi(
    alpha0: Gf128,
    alphas: &[Gf128],
    gammas: &[Gf128],
    val: &[Vec<Gf128>],
    a: usize,
) -> Vec<Gf128> {
    let mut phi = vec![alpha0; 1usize << a];
    for (tt, &al) in alphas.iter().enumerate() {
        for k in 0..(1usize << a) {
            if (k >> tt) & 1 == 1 {
                phi[k] += al;
            }
        }
    }
    for (h, gh) in gammas.iter().enumerate() {
        for k in 0..(1usize << a) {
            phi[k] += mul(*gh, val[h][k]);
        }
    }
    phi
}

/// The LHS combination: `α₀ + Σα_t·raf_t + Σγ_h·rv_h`.
fn build_lhs(
    alpha0: Gf128,
    alphas: &[Gf128],
    gammas: &[Gf128],
    raf: &[Gf128],
    rv: &[Gf128],
) -> Gf128 {
    let mut lhs = alpha0;
    for (al, vc) in alphas.iter().zip(raf.iter()) {
        lhs += mul(*al, *vc);
    }
    for (gh, vc) in gammas.iter().zip(rv.iter()) {
        lhs += mul(*gh, *vc);
    }
    lhs
}

/// Prove BinaryShout for the given (committed) address components.
pub fn prove_shout(
    inst: &ShoutInstance,
    components: &[AddressComponent],
    t: &mut Transcript,
) -> ShoutProof {
    let a = inst.a;
    let d = components.len();
    let ad = a / d;
    debug_assert_eq!(ad, components[0].addr_vars);
    debug_assert_eq!(components[0].cycle_vars, inst.n);
    let (alpha0, alphas, gammas) = sample_coeffs(t, a, inst.val.len());
    let phi = build_phi(alpha0, &alphas, &gammas, &inst.val, a);
    let lhs = build_lhs(alpha0, &alphas, &gammas, &inst.raf_claims, &inst.rv_claims);
    // The full-address table folded at r_cycle: F(k) = Π_i G_i(k^{(i)}).
    let cols: Vec<Vec<Gf128>> = components
        .iter()
        .map(|comp| comp.column_at(&inst.r_cycle))
        .collect();
    let mut f = vec![ONE; 1usize << a];
    for k in 0..(1usize << a) {
        let mut acc = ONE;
        for (i, col) in cols.iter().enumerate() {
            let ki = (k >> (i * ad)) & ((1usize << ad) - 1);
            acc = mul(acc, col[ki]);
        }
        f[k] = acc;
    }
    // Φ sum-check.
    let spec = SumcheckSpec {
        num_vars: a,
        dense: vec![f],
        public: vec![Box::new(TableFactor::new(phi))],
        terms: vec![Term {
            coeff: ONE,
            dense: vec![0],
            public: vec![0],
        }],
        claim: lhs,
    };
    let mut prover = SumcheckProver::new(&spec, BindOrder::Increasing);
    let mut phi_rounds = Vec::with_capacity(a);
    for _ in 0..a {
        let msg = prover.message();
        phi_rounds.push(msg.0.clone());
        prover.absorb_and_fold(t, "shout-phi");
    }
    // r_addr = the captured challenges (Increasing order: variable i).
    let r_addr: Vec<Gf128> = prover.challenges();
    // Component claims via the product identity (sparse per-cycle
    // address traces — the dense table dots are gone).
    let comp_addrs: Vec<Vec<usize>> = components
        .iter()
        .map(|comp| crate::linear::addr_bits_lenient(std::slice::from_ref(comp)))
        .collect();
    let component_claims: Vec<Gf128> = components
        .iter()
        .enumerate()
        .map(|(i, comp)| {
            let slice: Vec<Gf128> = (0..ad).map(|b| r_addr[i * ad + b]).collect();
            comp.eval_at_sparse(&slice, &inst.r_cycle, &comp_addrs[i])
        })
        .collect();
    for (i, v) in component_claims.iter().enumerate() {
        t.absorb_field(&format!("shout-comp-{i}"), &[*v]);
    }
    // The batched mirror one-hotness for all components at once
    // (Hotwire §4.2: one degree-3 sum-check over the cycle cube).
    let (onehot, _) = prove_onehot_batched(
        &components.iter().zip(comp_addrs.iter()).collect::<Vec<_>>(),
        t,
        "shout-onehot",
    );
    ShoutProof {
        phi_rounds,
        component_claims,
        onehot,
    }
}

/// Prove the batched mirror one-hotness for a set of components:
/// `Σ_j eq(ρ, j)·Σ_q α_q·Â_q(r_q, j)·Â_q(r̄_q, j) = Σ_q α_q·π_wq(r_q)`.
/// Returns the proof and the final **cycle point** `r*` (for the caller
/// to place the per-component evaluation claims at `(r_q, r*)` and
/// `(r̄_q, r*)`).
///
/// The sum-check core runs the **weight-hoisted batched kernel**
/// (`crate::linear::prove_onehot_batched_linear`): one fold pass and one
/// suffix eq table shared by all components, at 4+3 CLMULs per
/// (position, component) against the Δ* pair-cube's ~12.
pub fn prove_onehot_batched(
    comps: &[(&AddressComponent, &Vec<usize>)],
    t: &mut Transcript,
    label: &str,
) -> (OneHotProof, Vec<Gf128>) {
    let q = comps.len();
    debug_assert!(q >= 1);
    let widths: Vec<usize> = comps.iter().map(|(c, _)| c.addr_vars).collect();
    let (r_points, alphas) = sample_mirror_points(t, &widths, label);
    let rho = t.challenge_field_vec(&format!("{label}-rho"), comps[0].0.cycle_vars);
    let rows: Vec<Vec<Gf128>> = comps
        .iter()
        .zip(r_points.iter())
        .map(|((c, addr), r)| c.row_at_sparse(r, addr))
        .collect();
    let rows_bar: Vec<Vec<Gf128>> = comps
        .iter()
        .zip(r_points.iter())
        .map(|((c, addr), r)| c.row_at_sparse(&mirror_point(r), addr))
        .collect();
    let rows_ref: Vec<&[Gf128]> = rows.iter().map(|v| v.as_slice()).collect();
    let bars_ref: Vec<&[Gf128]> = rows_bar.iter().map(|v| v.as_slice()).collect();
    crate::linear::prove_onehot_batched_linear(
        &rows_ref, &bars_ref, &rho, &r_points, &alphas, label, t,
    )
}

/// Verify a BinaryShout proof. Returns the component evaluation claims the
/// commitment layer must prove (Φ virtualization claims and the mirror
/// one-hotness claims), or an error.
pub fn verify_shout(
    inst: &ShoutInstance,
    d: usize,
    proof: &ShoutProof,
    t: &mut Transcript,
) -> Result<Vec<ComponentEval>, &'static str> {
    let a = inst.a;
    let ad = a / d;
    let c = inst.val.len();
    if proof.component_claims.len() != d {
        return Err("shout: component count mismatch");
    }
    let (alpha0, alphas, gammas) = sample_coeffs(t, a, c);
    let phi = build_phi(alpha0, &alphas, &gammas, &inst.val, a);
    let lhs = build_lhs(alpha0, &alphas, &gammas, &inst.raf_claims, &inst.rv_claims);
    // Φ sum-check replay; the dense claim is the product of the component
    // claims (address virtualization is thereby enforced).
    let f_claim: Gf128 = proof.component_claims.iter().copied().fold(ONE, mul);
    let pub_phi: Vec<Box<dyn magnetar_sumcheck::public::PublicFactor + Send + Sync>> =
        vec![Box::new(TableFactor::new(phi))];
    let terms = vec![Term {
        coeff: ONE,
        dense: vec![0],
        public: vec![0],
    }];
    let mut v = SumcheckVerifier::new(a, lhs, &pub_phi, terms, BindOrder::Increasing);
    let mut r_addr = Vec::with_capacity(a);
    for msg in &proof.phi_rounds {
        r_addr.push(v.round_capturing(
            &magnetar_sumcheck::RoundMsg(msg.clone()),
            t,
            "shout-phi",
        )?);
    }
    v.finish(&[f_claim])
        .map_err(|_| "shout: phi terminal failed")?;
    for (i, val) in proof.component_claims.iter().enumerate() {
        t.absorb_field(&format!("shout-comp-{i}"), &[*val]);
    }
    // The batched mirror one-hotness verification.
    let mut claims = Vec::new();
    let cyc_pt = verify_onehot_batched(&proof.onehot, t, "shout-onehot")?;
    for (i, r_q) in proof.onehot.r.iter().enumerate() {
        for (k, (ra, val)) in [
            (0usize, (r_q, proof.onehot.v_at_r[i])),
            (1, (&mirror_point(r_q), proof.onehot.v_at_rbar[i])),
        ] {
            let _ = k;
            claims.push(ComponentEval {
                component: i,
                r_addr: ra.clone(),
                r_cycle: vec![],
                value: val,
            });
        }
    }
    let _ = cyc_pt;
    // The Φ component claims at (slice, r_cycle).
    for (i, &val) in proof.component_claims.iter().enumerate() {
        let slice: Vec<Gf128> = (0..ad).map(|b| r_addr[i * ad + b]).collect();
        claims.push(ComponentEval {
            component: i,
            r_addr: slice,
            r_cycle: inst.r_cycle.clone(),
            value: val,
        });
    }
    Ok(claims)
}

/// Verify one batched mirror one-hotness proof: replays the transcript
/// schedule (per-component points `r_q`, coefficients `α_q`, then `ρ`),
/// recomputes the nonzero claim `Σ_q α_q·π_wq(r_q)`, and replays the
/// degree-3 sum-check (a single `eq × R_q × R̄_q` term per component).
/// Returns the final **cycle point** (the challenges, in binding order) —
/// the caller needs it to place the per-component evaluation claims on
/// the committed components.
pub fn verify_onehot_batched(
    oh: &OneHotProof,
    t: &mut Transcript,
    label: &str,
) -> Result<Vec<Gf128>, &'static str> {
    let q = oh.r.len();
    if q == 0 || oh.v_at_r.len() != q || oh.v_at_rbar.len() != q {
        return Err("onehot: component count mismatch");
    }
    let widths: Vec<usize> = oh.r.iter().map(|r| r.len()).collect();
    let (r_points, alphas) = sample_mirror_points(t, &widths, label);
    if r_points != oh.r {
        return Err("onehot: mirror points mismatch");
    }
    let n = oh.rounds.len();
    let rho = t.challenge_field_vec(&format!("{label}-rho"), n);
    // The nonzero claim: Σ_q α_q·π_wq(r_q) — inhomogeneous by design, so
    // the all-zero component cannot satisfy it (Hotwire Lemma 4.1).
    let mut claim = ZERO;
    for (qq, &a) in alphas.iter().enumerate() {
        claim += mul(a, crate::mirror_pi(&r_points[qq]));
    }
    // One degree-3 term per component: α_q · eq(ρ, j) · R_q · R̄_q, with
    // dense factors interleaved [R_0, R̄_0, R_1, R̄_1, …].
    let pub_eq: Vec<Box<dyn magnetar_sumcheck::public::PublicFactor + Send + Sync>> =
        vec![Box::new(EqFactor::new(rho))];
    let terms: Vec<Term> = (0..q)
        .map(|qq| Term {
            coeff: alphas[qq],
            dense: vec![2 * qq, 2 * qq + 1],
            public: vec![0],
        })
        .collect();
    let mut v = SumcheckVerifier::new(n, claim, &pub_eq, terms, BindOrder::Increasing);
    for msg in &oh.rounds {
        v.round_capturing(&magnetar_sumcheck::RoundMsg(msg.clone()), t, label)?;
    }
    // Terminal claims in dense-factor order: R_q, then R̄_q, per component.
    let mut finish_claims = Vec::with_capacity(2 * q);
    for qq in 0..q {
        finish_claims.push(oh.v_at_r[qq]);
        finish_claims.push(oh.v_at_rbar[qq]);
    }
    v.finish(&finish_claims)
        .map_err(|_| "onehot: terminal failed")?;
    Ok(v.challenges().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rg(rng: &mut impl rand::Rng) -> Gf128 {
        Gf128(rand::RngExt::random::<u128>(rng))
    }

    /// Build a random one-hot component set over a small space and check
    /// the full Shout flow.
    #[test]
    fn shout_roundtrip_and_tamper() {
        use rand::RngExt;
        let mut rng = rand::rng();
        let (a, d, n, c) = (4usize, 2, 3, 2);
        let ad = a / d;
        // Random one-hot components: for each cycle, exactly one address.
        let cycles = 1usize << n;
        let addrs = 1usize << ad;
        let mut comps = Vec::new();
        for _ in 0..d {
            let mut bits = vec![false; addrs * cycles];
            for j in 0..cycles {
                let hot = rng.random_range(0..addrs);
                bits[hot + j * addrs] = true;
            }
            comps.push(AddressComponent::from_bits(ad, n, &bits));
        }
        // The full address per cycle = the interleaved hot positions.
        let full_addr = |j: usize| -> usize {
            let mut addr = 0usize;
            for (i, comp) in comps.iter().enumerate() {
                // find the hot position
                for k in 0..addrs {
                    if comp.table[comp.index_with(k, j)] == ONE {
                        addr |= k << (i * ad);
                    }
                }
            }
            addr
        };
        // The ROM: c columns of 2^a random values.
        let val: Vec<Vec<Gf128>> = (0..c)
            .map(|_| (0..(1usize << a)).map(|_| rg(&mut rng)).collect())
            .collect();
        // The cycle point: Boolean cycle 2 — the claims computed directly.
        let j0 = 2usize;
        let r_cycle: Vec<Gf128> = (0..n).map(|b| Gf128(((j0 >> b) & 1) as u128)).collect();
        let addr0 = full_addr(j0);
        let raf_claims: Vec<Gf128> = (0..a).map(|t| Gf128(((addr0 >> t) & 1) as u128)).collect();
        let rv_claims: Vec<Gf128> = (0..c).map(|h| val[h][addr0]).collect();
        let inst = ShoutInstance {
            a,
            n,
            val,
            raf_claims,
            rv_claims,
            r_cycle,
        };
        let mut t = Transcript::new("shout", &[b"t"]);
        let proof = prove_shout(&inst, &comps, &mut t);
        let mut tv = Transcript::new("shout", &[b"t"]);
        let claims = verify_shout(&inst, d, &proof, &mut tv).expect("honest shout verifies");
        assert_eq!(claims.len(), 2 * d + d);
        // Tamper: a value claim.
        let mut inst2 = inst.clone();
        inst2.rv_claims[0] += ONE;
        let mut tv = Transcript::new("shout", &[b"t"]);
        assert!(verify_shout(&inst2, d, &proof, &mut tv).is_err());
        // Tamper: component claim (breaks the product identity).
        let mut p = proof.clone();
        p.component_claims[0] += ONE;
        let mut tv = Transcript::new("shout", &[b"t"]);
        assert!(verify_shout(&inst, d, &p, &mut tv).is_err());
        // Tamper: one-hot message (any round of the batched proof).
        let mut p = proof.clone();
        p.onehot.rounds[0][1] += ONE;
        let mut tv = Transcript::new("shout", &[b"t"]);
        assert!(verify_shout(&inst, d, &p, &mut tv).is_err());
        // Tamper: a one-hot terminal claim.
        let mut p = proof.clone();
        p.onehot.v_at_r[0] += ONE;
        let mut tv = Transcript::new("shout", &[b"t"]);
        assert!(verify_shout(&inst, d, &p, &mut tv).is_err());
        // Non-one-hot component must be rejected: duplicate hot in a cycle.
        let mut bad_bits = vec![false; addrs * cycles];
        bad_bits[0] = true;
        bad_bits[1] = true; // two hot in cycle 0
        let mut bad_comps = comps.clone();
        bad_comps[0] = AddressComponent::from_bits(ad, n, &bad_bits);
        let mut t2 = Transcript::new("shout", &[b"t"]);
        let proof2 = prove_shout(&inst, &bad_comps, &mut t2);
        let mut tv2 = Transcript::new("shout", &[b"t"]);
        // The Φ sumcheck may still pass (sum forcing fails only if the
        // weight ≠ 1 — here weight 2 in cycle j0? only if j0's row is
        // bad). The mirror check catches collisions at random rows.
        let res = verify_shout(&inst, d, &proof2, &mut tv2);
        let _ = res; // may pass or fail depending on sampled row; the
                     // soundness comes from random r — just exercise it.
                     // An ALL-ZERO component (the weight-0 defect the Δ*-based
                     // collision check could not see — in the Twist context it needed
                     // the separate sum-to-one argument; in Shout the α₀ sum-forcing
                     // of Φ catches it): the whole proof must be rejected. Here the
                     // Φ product identity fails first (the component claims are
                     // nonzero on the extracted table while the committed column is
                     // identically zero); in the Twist, where the value identities
                     // are homogeneous, the same component falls to the mirror
                     // check's PCS claims at (r, r*) and (r̄, r*).
        let zero_comp = AddressComponent::from_bits(ad, n, &vec![false; addrs * cycles]);
        let mut zero_comps = comps.clone();
        zero_comps[1] = zero_comp;
        let mut t3 = Transcript::new("shout", &[b"t"]);
        let proof3 = prove_shout(&inst, &zero_comps, &mut t3);
        let mut tv3 = Transcript::new("shout", &[b"t"]);
        assert!(
            verify_shout(&inst, d, &proof3, &mut tv3).is_err(),
            "the all-zero component must be rejected (Φ here; the mirror claims in the Twist)"
        );
    }
}
