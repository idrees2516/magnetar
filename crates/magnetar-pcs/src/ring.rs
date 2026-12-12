//! Ring switching (paper §5.2 / [13]): reduce a virtual evaluation claim on
//! a **bit-valued** vector to claims on its **packed** `K`-valued
//! representation, discharged against the main codeword commitment.
//!
//! ## The commitment-free construction (Diamond–Posen, ePrint 2024/504 §4–5)
//!
//! The bit table `w: {0,1}^n × {0,1}^7 → B` is packed as
//! `P(u) = Σ_b β_b w(u, b)` (polynomial basis: bit `b` of `P(u)` *is*
//! `w(u, b)`). A claim `ŵ(r_A, r_B) = y` discharges as:
//!
//! 1. **The partial evaluations**. The prover sends the 128 values
//!    `s_b = ŵ_b(r_A) = Σ_u eq(r_A,u)·w(u,b)` — one pass over the packed
//!    table. The verifier checks the recombination
//!    `y = Σ_b eq(r_B,b)·s_b`, which pins the claim to the `s_b`.
//! 2. **The row batch**. The verifier samples `ρ ← K^7` and derives
//!    `σ = fold(s, eq(ρ,·))` — the bit-transpose pairing
//!    `Σ_i eq(ρ,i)·b_i` with `b_i = Σ_j bit_i(s_j)·β_j`.
//! 3. **One sum-check over the word cube** with the **packed table itself**
//!    as the dense factor and the **transparent** factor
//!    `A(u) = φ_{eq(ρ,·)}(eq(r_A, u))`:
//!    `Σ_u P(u)·A(u) = σ`.
//!    The identity is exact: both sides are the `β_j`-packed
//!    `eq(ρ)`-projections of the per-plane partial sums, so the honest
//!    proof passes by algebra. Every round binds a fresh word challenge
//!    `r̃`, ending at the product claim `P̂(r̃)·A(r̃)`.
//! 4. **The main codeword's own fold chain at the same challenges** —
//!    levels `1..=n` fresh, level `0` **the commitment itself** — with
//!    correlated path queries and the tail. No second encode, no separate
//!    `C`-codeword, no anchors: the chain *is* the committed argument.
//!
//! ## Soundness
//!
//! The `s_b` are pinned by two independent checks. The recombination ties
//! `y` to them; the row batch ties them to the committed table: completing
//! the sum-check and the chain certifies
//! `Σ_u P(u)·A(u) = fold(s, eq(ρ,·))`, and since the committed table's own
//! partials `s*` satisfy the same identity with `A` (the correctness
//! identity), any deviation `s ≠ s*` must satisfy
//! `Σ_i eq(ρ,i)·E_i = 0` for the bit-transpose error `E ≠ 0` — a nonzero
//! multilinear polynomial in `ρ` that vanishes with probability at most
//! `7/2^128` (Schwartz–Zippel). With `s` pinned, the recombination pins
//! `y = ŵ(r_A, r_B)` for the *committed* table, and the sum-check plus
//! the fold chain carry the packed claim `P̂(r̃)` with the standard
//! FRI-style proximity analysis of the main PCS (crate docs).

use crate::deep::{DeepChain, DeepLayerProof, DeepVerify};
use crate::eval::{level_domain, PcsParams, PcsStatement};
use magnetar_field::{eq_coefficients, mul, EqBits, Gf128, PhiTab, ONE, ZERO};
use magnetar_hash::{MerkleTree, Transcript, DIGEST};
use magnetar_sumcheck::{
    engine::{SumcheckProver, SumcheckVerifier},
    BindOrder, SumcheckSpec, Term,
};
use rayon::prelude::*;

/// A ring-switch proof for one bit-vector claim: the DP24 reduction plus
/// the main codeword's fold chain.
#[derive(Clone, Debug)]
pub struct RingProof {
    /// The 128 per-plane partial evaluations `s_b = ŵ_b(r_A)`.
    pub partials: Vec<Gf128>,
    /// The sum-check round messages (the packed-cube sum-check).
    pub rounds: Vec<Vec<Gf128>>,
    /// Merkle roots of fold levels `1..=n` (level 0 is the commitment).
    pub level_caps: Vec<Vec<[u8; DIGEST]>>,
    /// `D_n(0)`: the level-n terminal at ε = 0.
    pub terminal_claim: Gf128,
    /// The correlated query walks.
    pub queries: Vec<PathQuery>,
    /// The fully revealed tail (groups covering the `2^k` level-n values).
    pub tail: Vec<(Vec<Gf128>, Vec<[u8; DIGEST]>)>,
    /// The BEEP layer (present iff the DEEP parameters are on).
    pub deep: Option<DeepLayerProof>,
    /// The proof-of-work nonce gating the query draws (0 when off).
    pub query_nonce: u64,
}

/// The transparent row-batched eq-indicator
/// `A(u) = φ_{eq(ρ,·)}(eq(z, u))` — multilinear in `u` (each coordinate of
/// a product of per-variable-linear elements is multilinear over the
/// Boolean cube), verifier-evaluable in `O(n)` without any table.
#[derive(Clone, Debug)]
pub struct RingEqInd {
    /// The word point `z` (= `r_A`).
    pub z: Vec<Gf128>,
    /// The row-batch coefficients `eq(ρ, ·)`.
    pub rb: [Gf128; 128],
}

impl RingEqInd {
    /// The DP24 tensor-algebra evaluation — the multilinear extension of
    /// the materialized Boolean table. (The *formula*
    /// `φ_rb(eq(z, ·))` agrees with the table on the Boolean cube but is
    /// **not** multilinear — the coordinate functionals are only
    /// F₂-linear — so it may NOT be used off the cube. The tensor
    /// recursion below is the correct extension: linear in each `q_i` by
    /// construction, and agreeing with the table on the cube.)
    fn tensor_eval(&self, point: &[Gf128]) -> Gf128 {
        // T = from_vertical(ONE): a 128-component tensor state t with
        // t[0] = 1. Each word coordinate applies
        //   T ← T + z_i·T (vertical scale) + H(q_i)·T (horizontal scale),
        // where the horizontal multiplication by q_i sends component k to
        // Σ_j [β_j·q_i]_k · t_j (the transpose of the multiplication
        // matrix, β_j = x^j).
        let mut t = vec![ZERO; 128];
        t[0] = ONE;
        for (&z_i, &q_i) in self.z.iter().zip(point.iter()) {
            let mut new_t = t.clone();
            for j in 0..128usize {
                let tj = t[j];
                if tj == ZERO {
                    continue;
                }
                new_t[j] += mul(tj, z_i);
                let h = mul(Gf128(1u128 << j), q_i);
                let mut bits = h.0;
                while bits != 0 {
                    let k = bits.trailing_zeros() as usize;
                    new_t[k] += tj;
                    bits &= bits - 1;
                }
            }
            t = new_t;
        }
        // fold_vertical: the transpose-pairing with the row-batch
        // coefficients (the same fold as the partials').
        fold_partials(&t, &self.rb)
    }
}

impl magnetar_sumcheck::public::PublicFactor for RingEqInd {
    fn num_vars(&self) -> usize {
        self.z.len()
    }

    fn materialize(&self) -> Vec<Gf128> {
        let eq = EqBits::build(&self.z).values;
        let tab = PhiTab::build(&self.rb);
        eq.par_iter().map(|&e| tab.apply(e)).collect()
    }

    fn eval_at(&self, point: &[Gf128]) -> Gf128 {
        self.tensor_eval(point)
    }
}

/// The bit-transpose fold `σ = Σ_i rb_i·b_i` with
/// `b_i = Σ_j bit_i(s_j)·β_j` — the row-batch pairing of the partials.
#[inline]
pub fn fold_partials(s: &[Gf128], rb: &[Gf128; 128]) -> Gf128 {
    let mut acc = ZERO;
    for i in 0..128 {
        let mut bits = 0u128;
        for (j, &s_j) in s.iter().enumerate() {
            if (s_j.0 >> i) & 1 == 1 {
                bits |= 1u128 << j;
            }
        }
        acc += mul(rb[i], Gf128(bits));
    }
    acc
}

/// The 128 per-plane partial evaluations
/// `s_b = Σ_u eq(r_A, u)·bit_b(P(u))` — one popcount-driven pass over the
/// packed table with the eq table (parallel over chunks).
fn partial_evals(eq_z: &[Gf128], packed: &[Gf128]) -> Vec<Gf128> {
    debug_assert_eq!(eq_z.len(), packed.len());
    packed
        .par_iter()
        .zip(eq_z.par_iter())
        .fold(
            || [ZERO; 128],
            |mut acc, (&p, &e)| {
                let mut bits = p.0;
                while bits != 0 {
                    let b = bits.trailing_zeros() as usize;
                    acc[b] += e;
                    bits &= bits - 1;
                }
                acc
            },
        )
        .reduce(
            || [ZERO; 128],
            |mut a, b| {
                for (x, y) in a.iter_mut().zip(b.iter()) {
                    *x += *y;
                }
                a
            },
        )
        .to_vec()
}

/// A one-shot phase timer (the crate's `STimer` shape, shared with
/// `ring_split`; prints under `MAGNETAR_TIME=1`).
struct RTimer {
    enabled: bool,
    label: &'static str,
    start: std::time::Instant,
}
impl RTimer {
    fn new(label: &'static str) -> Self {
        RTimer {
            enabled: std::env::var_os("MAGNETAR_TIME").is_some(),
            label,
            start: std::time::Instant::now(),
        }
    }
}
impl Drop for RTimer {
    fn drop(&mut self) {
        if self.enabled {
            eprintln!(
                "[time] {:<24} {:>9.1} ms",
                self.label,
                self.start.elapsed().as_secs_f64() * 1e3
            );
        }
    }
}

/// Prove the bit-claim `ŵ(r_A, r_B) = y`, where the bit vector is given by
/// its packed table `P` — the **main committed table**. `main_codeword` /
/// `main_tree` belong to the main commitment; the fold chain reuses the
/// codeword, so there is no second encode and no separate level-0 tree.
#[allow(clippy::too_many_arguments)]
pub fn prove_ring_switch(
    params: &PcsParams,
    main_codeword: &crate::code::Codeword,
    main_tree: &MerkleTree,
    packed: &[Gf128],
    r_a: &[Gf128],
    r_b: &[Gf128; 7],
    y: Gf128,
    t: &mut Transcript,
) -> RingProof {
    let n = packed.len().trailing_zeros() as usize;
    debug_assert_eq!(r_a.len(), n);
    let _rt_all = RTimer::new("ring-total");
    // ---- 1. The partial evaluations s_b (one packed pass).
    let _rt_partial = RTimer::new("ring-partials");
    let eq_z = EqBits::build(r_a).values;
    let partials = partial_evals(&eq_z, packed);
    drop(eq_z);
    drop(_rt_partial);
    // The honest identity: the partials recombine to the claim (the
    // verifier checks this; asserting it catches prover-side wiring bugs).
    {
        let c = eq_coefficients(r_b);
        let mut lhs = ZERO;
        for (b, &s_b) in partials.iter().enumerate() {
            lhs += mul(c[b], s_b);
        }
        debug_assert_eq!(
            lhs, y,
            "ring: the honest partials must recombine to the claim"
        );
    }
    t.absorb_field("ring-partials", &partials);
    // ---- 2. The row batch: sample rho, derive sigma.
    let rho_vec = t.challenge_field_vec("ring-rho", 7);
    let mut rho = [ZERO; 7];
    rho.copy_from_slice(&rho_vec);
    let rb = eq_coefficients(&rho);
    let sigma = fold_partials(&partials, &rb);
    // ---- 3. One sum-check over the word cube: dense = P, public = A.
    let ind = RingEqInd {
        z: r_a.to_vec(),
        rb,
    };
    let spec = SumcheckSpec {
        num_vars: n,
        dense: vec![packed.to_vec()],
        public: vec![Box::new(ind)],
        terms: vec![Term {
            coeff: Gf128(1),
            dense: vec![0],
            public: vec![0],
        }],
        claim: sigma,
    };
    let _rt_spec = RTimer::new("ring-spec-new");
    let mut prover = SumcheckProver::new(&spec, BindOrder::Increasing);
    drop(_rt_spec);
    let mut rounds = Vec::with_capacity(n);
    let mut challenges = Vec::with_capacity(n);
    // ---- 3b. The BEEP layer's state: one DEEP chain on the main
    //     codeword's fold chain, bound out-of-domain before round 0.
    //     The schedule is the LADDER's least-work selection for this
    //     geometry (the verifier derives the same from the public
    //     `k`/`n`), not the hand-set defaults: the m DEEP samples make
    //     the sampling error fall exponentially, so the least-work point
    //     trades a sample or two for a large cut in the per-round
    //     proof-of-work grinding.
    let deep = params.deep.derive_for(params.k, n);
    let deep_on = deep.is_on();
    let _rt_prover = RTimer::new("ring-prover-new");
    let mut chain = deep_on.then(|| DeepChain::new(main_codeword.values.len()));
    drop(_rt_prover);
    let mut deep_proof = if deep_on {
        let mut dlp = DeepLayerProof::default();
        let _rt_bind = RTimer::new("ring-deep-bind");
        if deep.bind_points > 0 {
            let (answers, _zetas, nonce) = chain.as_mut().unwrap().bind(
                t,
                &main_codeword.values,
                deep.bind_points,
                deep.bind_grind,
                "ring",
            );
            dlp.bind_answers = vec![answers];
            dlp.bind_nonce = nonce;
        }
        drop(_rt_bind);
        dlp
    } else {
        DeepLayerProof::default()
    };
    // The fold chain now runs *inside* the round loop: the DEEP answers
    // must be answered before each fold challenge is drawn. Level 0 is
    // the commitment itself; the trees are built after the rounds.
    let mut cw = main_codeword.clone();
    let mut values = Vec::with_capacity(n + 1);
    values.push(cw.values.clone());
    let mut sc_ns = 0u128;
    let mut deep_ns = 0u128;
    let mut fold_ns = 0u128;
    for _ in 0..n {
        let t0 = std::time::Instant::now();
        let msg = prover.message();
        rounds.push(msg.0.clone());
        // Absorb the round message with the engine's byte format (the
        // DEEP layer's draws are bound to it).
        let mut buf = Vec::with_capacity(msg.0.len() * 16);
        for cf in &msg.0 {
            buf.extend_from_slice(&magnetar_hash::fe_to_bytes(*cf));
        }
        t.absorb_bytes("ring-eval", &buf);
        let t1 = std::time::Instant::now();
        sc_ns += t0.elapsed().as_nanos();
        let r = if let Some(ch) = chain.as_mut() {
            let (answers, dmsg, r, _zetas, nonce) =
                ch.round(t, &cw.values, deep.samples, deep.fold_grind, "ring");
            deep_proof.rounds.push(vec![dmsg]);
            deep_proof.answers.push(vec![answers]);
            deep_proof.nonces.push(nonce);
            r
        } else {
            t.challenge_field("ring-eval")
        };
        let t2 = std::time::Instant::now();
        deep_ns += t1.elapsed().as_nanos();
        prover.fold_msg(&msg, r);
        cw = cw.fold(0, r);
        values.push(cw.values.clone());
        fold_ns += t2.elapsed().as_nanos();
        challenges.push(r);
    }
    if std::env::var_os("MAGNETAR_TIME").is_some() {
        eprintln!(
            "[time] {:<24} {:>9.1} ms",
            "ring-rounds-sc",
            sc_ns as f64 / 1e6
        );
        eprintln!(
            "[time] {:<24} {:>9.1} ms",
            "ring-rounds-deep",
            deep_ns as f64 / 1e6
        );
        eprintln!(
            "[time] {:<24} {:>9.1} ms",
            "ring-rounds-fold",
            fold_ns as f64 / 1e6
        );
    }
    let (claims, _) = prover.finish();
    let terminal_claim = claims[0];
    t.absorb_field("ring-terminal", &[terminal_claim]);
    // ---- 4. The fold chain's trees (levels 1..=n; level 0 is the
    //     commitment — its cap row is the statement's).
    let _rt_trees = RTimer::new("ring-trees");
    let mut trees = Vec::with_capacity(n);
    for (i, _) in challenges.iter().enumerate() {
        trees.push(MerkleTree::build_batched(
            &level_domain(&params.domain, i + 1),
            &values[i + 1],
            crate::eval::fold_tree_width(values[i + 1].len()),
        ));
    }
    let level_caps: Vec<Vec<[u8; DIGEST]>> = trees
        .iter()
        .map(|tr| {
            tr.cap_row(crate::eval::cap_height(params.queries, tr.depth()))
                .to_vec()
        })
        .collect();
    for (i, cap) in level_caps.iter().enumerate() {
        let mut flat = Vec::with_capacity(cap.len() * DIGEST);
        for d in cap {
            flat.extend_from_slice(d);
        }
        t.absorb_bytes(&format!("ring-cap-{}", i + 1), &flat);
    }
    drop(_rt_trees);
    // Correlated queries (level 0 opens against the commitment's tree),
    // drawn behind the query-grind proof of work when the DEEP layer is on.
    let _rt_q = RTimer::new("ring-queries");
    let query_nonce = if deep_on {
        t.grind_pow("ring-query-pow", deep.query_grind.threshold())
    } else {
        0
    };
    let base_leaves = main_tree.n_leaves() as u64;
    let main_h = crate::eval::cap_height(params.queries, main_tree.depth());
    let chain_h: Vec<usize> = trees
        .iter()
        .map(|tr| crate::eval::cap_height(params.queries, tr.depth()))
        .collect();
    let mut queries = Vec::with_capacity(params.queries);
    for qi in 0..params.queries {
        let pos = t.challenge_index(&format!("ring-query-{qi}"), base_leaves) as usize;
        queries.push(build_query(
            main_tree,
            &trees,
            &values,
            pos,
            main_h,
            &chain_h,
        ));
    }
    // Tail.
    let tail_tree = trees.last().expect("n >= 1 for a real witness");
    let tail_vals = values.last().unwrap();
    let w_tail = tail_tree.width();
    let h_tail = chain_h[n - 1];
    let tail: Vec<(Vec<Gf128>, Vec<[u8; DIGEST]>)> = (0..tail_vals.len() / w_tail)
        .map(|g| {
            let (_, path) = tail_tree.open_capped(g * w_tail, h_tail);
            (tail_vals[g * w_tail..g * w_tail + w_tail].to_vec(), path)
        })
        .collect();
    RingProof {
        partials,
        rounds,
        level_caps,
        terminal_claim,
        queries,
        tail,
        deep: deep_on.then_some(deep_proof),
        query_nonce,
    }
}

/// One level's openings along a correlated query path — the batched
/// group format: `a`/`b` are adjacent, one leaf group covers both; `c`'s
/// group at the next level is revealed alongside (eval.rs's shape).
#[derive(Clone, Debug)]
pub struct LevelOpen {
    /// Pair value at the fold bit = 0.
    pub a: Gf128,
    /// Pair value at the fold bit = 1.
    pub b: Gf128,
    /// Image value in the next level.
    pub c: Gf128,
    /// The leaf group covering `a`/`b` at this level.
    pub a_vals: Vec<Gf128>,
    /// The leaf group covering `c` at the next level.
    pub c_vals: Vec<Gf128>,
    pub a_path: Vec<[u8; DIGEST]>,
    pub c_path: Vec<[u8; DIGEST]>,
}

/// A full correlated walk: level 0 → n (the ring's own per-value shape).
#[derive(Clone, Debug)]
pub struct PathQuery {
    pub levels: Vec<LevelOpen>,
}

fn build_query(
    main_tree: &MerkleTree,
    trees: &[MerkleTree],
    values: &[Vec<Gf128>],
    pos: usize,
    main_h: usize,
    chain_h: &[usize],
) -> PathQuery {
    let n = trees.len();
    let mut levels = Vec::with_capacity(n);
    let mut idx = pos;
    for i in 0..n {
        let a_idx = idx & !1usize;
        let b_idx = idx | 1usize;
        let next_idx = idx >> 1;
        // Level i's tree: the main commitment's for i = 0, the fold
        // chain's own (level i) for i ≥ 1; `values[i]` holds its codeword.
        // c at level i+1 is always the chain's trees[i] (levels 1..=n);
        // each walk stops at its tree's cap entry.
        let (tree_i, w_i, h_i) = if i == 0 {
            (main_tree, main_tree.width(), main_h)
        } else {
            (&trees[i - 1], trees[i - 1].width(), chain_h[i - 1])
        };
        let tree_next = &trees[i];
        let w_next = tree_next.width();
        let g = a_idx / w_i;
        let g_next = next_idx / w_next;
        let (_, a_path) = tree_i.open_capped(a_idx, h_i);
        let (_, c_path) = tree_next.open_capped(next_idx, chain_h[i]);
        levels.push(LevelOpen {
            a: values[i][a_idx],
            b: values[i][b_idx],
            a_vals: values[i][g * w_i..g * w_i + w_i].to_vec(),
            a_path,
            c: values[i + 1][next_idx],
            c_vals: values[i + 1][g_next * w_next..g_next * w_next + w_next].to_vec(),
            c_path,
        });
        idx = next_idx;
    }
    PathQuery { levels }
}

/// Verify a ring-switch proof for the claim `ŵ(r_A, r_B) = y` against the
/// main commitment `main_stmt`.
pub fn verify_ring_switch(
    main_stmt: &PcsStatement,
    params: &PcsParams,
    r_a: &[Gf128],
    r_b: &[Gf128; 7],
    y: Gf128,
    proof: &RingProof,
    t: &mut Transcript,
) -> Result<(), &'static str> {
    let n = main_stmt.n;
    if r_a.len() != n {
        return Err("ring: point length mismatch");
    }
    if proof.partials.len() != 128 {
        return Err("ring: partial count mismatch");
    }
    if proof.rounds.len() != n || proof.level_caps.len() != n {
        return Err("ring: proof shape mismatch");
    }
    if proof.queries.len() != params.queries {
        return Err("ring: query count mismatch");
    }
    // ---- 1. The recombination: y == Σ_b eq(r_B, b)·s_b.
    let c = eq_coefficients(r_b);
    let mut lhs = ZERO;
    for (b, &s_b) in proof.partials.iter().enumerate() {
        lhs += mul(c[b], s_b);
    }
    if lhs != y {
        return Err("ring: partial recombination mismatch");
    }
    t.absorb_field("ring-partials", &proof.partials);
    // ---- 2. The row batch: rho, sigma (verifier-derived).
    let rho_vec = t.challenge_field_vec("ring-rho", 7);
    let mut rho = [ZERO; 7];
    rho.copy_from_slice(&rho_vec);
    let rb = eq_coefficients(&rho);
    let sigma = fold_partials(&proof.partials, &rb);
    // ---- 3. Replay the sum-check (captures the fold challenges).
    let ind = RingEqInd {
        z: r_a.to_vec(),
        rb,
    };
    let public: Vec<Box<dyn magnetar_sumcheck::public::PublicFactor + Send + Sync>> =
        vec![Box::new(ind)];
    let terms = vec![Term {
        coeff: Gf128(1),
        dense: vec![0],
        public: vec![0],
    }];
    let mut verifier = SumcheckVerifier::new(n, sigma, &public, terms, BindOrder::Increasing);
    let mut challenges = Vec::with_capacity(n);
    // The BEEP layer's mirror (one DEEP chain on the main codeword). The
    // schedule is the ladder's least-work derivation — identical to the
    // prover's from the same public geometry.
    let deep = params.deep.derive_for(params.k, n);
    let deep_on = deep.is_on();
    if deep_on != proof.deep.is_some() {
        return Err("ring: deep layer presence mismatch");
    }
    let mut dv = deep_on.then(|| DeepVerify::new(n, params.k));
    if let (Some(dv), Some(dp)) = (dv.as_mut(), proof.deep.as_ref()) {
        if dp.bind_answers.len() > 1 {
            return Err("ring: deep bind answer chain count mismatch");
        }
        if !dp.bind_answers.is_empty() {
            if !dv.bind(
                t,
                &dp.bind_answers[0],
                dp.bind_nonce,
                deep.bind_grind,
                "ring",
            ) {
                return Err("ring: deep bind nonce invalid");
            }
        }
    }
    for (i, msg) in proof.rounds.iter().enumerate() {
        let round_msg = magnetar_sumcheck::RoundMsg(msg.clone());
        // Absorb with the engine's byte format, then run the DEEP layer's
        // draws before the challenge (the BEEP ordering).
        let mut buf = Vec::with_capacity(msg.len() * 16);
        for cf in msg {
            buf.extend_from_slice(&magnetar_hash::fe_to_bytes(*cf));
        }
        t.absorb_bytes("ring-eval", &buf);
        let r = if let (Some(dv), Some(dp)) = (dv.as_mut(), proof.deep.as_ref()) {
            let answers = dp
                .answers
                .get(i)
                .and_then(|a| a.first())
                .ok_or("ring: deep answers missing")?;
            let dmsg = dp
                .rounds
                .get(i)
                .and_then(|m| m.first().copied())
                .ok_or("ring: deep round message missing")?;
            let nonce = dp.nonces.get(i).copied().unwrap_or(0);
            let (r, _zetas) = dv.round(t, dmsg, answers, nonce, deep.fold_grind, "ring")?;
            r
        } else {
            t.challenge_field("ring-eval")
        };
        verifier.round_external(&round_msg, r)?;
        challenges.push(r);
    }
    verifier.finish(&[proof.terminal_claim])?;
    t.absorb_field("ring-terminal", &[proof.terminal_claim]);
    // ---- 4. Level caps (heights derived from public geometry).
    let leaves_at = |lvl: usize| -> u64 { 1u64 << (n - lvl + params.k) };
    let level_h = |lvl: usize| -> usize {
        let w = crate::eval::fold_tree_width(leaves_at(lvl) as usize);
        let n_groups = ((leaves_at(lvl) as usize) / w).max(1);
        let depth = if n_groups == 1 {
            0
        } else {
            n_groups.trailing_zeros() as usize
        };
        crate::eval::cap_height(params.queries, depth)
    };
    for (i, cap) in proof.level_caps.iter().enumerate() {
        let h = level_h(i + 1);
        if cap.len() != 1usize << h {
            return Err("ring: level cap row shape mismatch");
        }
        let mut flat = Vec::with_capacity(cap.len() * DIGEST);
        for d in cap {
            flat.extend_from_slice(d);
        }
        t.absorb_bytes(&format!("ring-cap-{}", i + 1), &flat);
    }
    // ---- 4b. The query-grind mirror.
    if deep_on {
        if !t.verify_pow(
            "ring-query-pow",
            proof.query_nonce,
            deep.query_grind.threshold(),
        ) {
            return Err("ring: query grind nonce invalid");
        }
    }
    // ---- 5. Correlated queries against the main commitment's chain.
    for (qi, q) in proof.queries.iter().enumerate() {
        let pos = t.challenge_index(&format!("ring-query-{qi}"), leaves_at(0)) as usize;
        if q.levels.len() != n {
            return Err("ring: query level count mismatch");
        }
        let mut idx = pos;
        for (i, lvl) in q.levels.iter().enumerate() {
            let a_idx = idx & !1usize;
            let b_idx = idx | 1usize;
            let next_idx = idx >> 1;
            let dom_i = level_domain(&main_stmt.domain, i);
            let expected_cap: &[[u8; DIGEST]] = if i == 0 {
                &main_stmt.cap
            } else {
                &proof.level_caps[i - 1]
            };
            let w_i = crate::eval::fold_tree_width(leaves_at(i) as usize);
            if lvl.a_vals.len() != w_i {
                return Err("ring: leaf group width mismatch (a)");
            }
            // The a/b pair group: one digest + one path covers both values.
            let leaf = MerkleTree::leaf_digest_of_batched(
                &dom_i,
                leaves_at(i) as usize,
                w_i,
                a_idx,
                &lvl.a_vals,
            );
            MerkleTree::verify_batched_capped(
                &dom_i,
                leaves_at(i) as usize,
                w_i,
                a_idx,
                leaf,
                &lvl.a_path,
                expected_cap,
            )
            .map_err(|_| "ring: query path a invalid")?;
            if lvl.a_vals[a_idx % w_i] != lvl.a {
                return Err("ring: leaf group does not contain a");
            }
            if b_idx / w_i != a_idx / w_i {
                return Err("ring: pair straddles leaf groups");
            }
            if lvl.a_vals[b_idx % w_i] != lvl.b {
                return Err("ring: leaf group does not contain b");
            }
            let dom_next = level_domain(&main_stmt.domain, i + 1);
            let w_next = crate::eval::fold_tree_width(leaves_at(i + 1) as usize);
            if lvl.c_vals.len() != w_next {
                return Err("ring: leaf group width mismatch (c)");
            }
            let leaf = MerkleTree::leaf_digest_of_batched(
                &dom_next,
                leaves_at(i + 1) as usize,
                w_next,
                next_idx,
                &lvl.c_vals,
            );
            let rc = MerkleTree::verify_batched_capped(
                &dom_next,
                leaves_at(i + 1) as usize,
                w_next,
                next_idx,
                leaf,
                &lvl.c_path,
                &proof.level_caps[i],
            )
            .map_err(|_| "ring: query path c invalid")?;
            if lvl.c_vals[next_idx % w_next] != lvl.c {
                return Err("ring: leaf group does not contain c");
            }
            // Fold relation: (1+r)·a + r·b = c.
            let folded = lvl.a + mul(challenges[i], lvl.a + lvl.b);
            if folded != lvl.c {
                return Err("ring: fold relation failed");
            }
            idx = next_idx;
        }
    }
    // ---- 6. Tail.
    let w_tail = crate::eval::fold_tree_width(1usize << params.k);
    let n_tail_groups = (1usize << params.k) / w_tail;
    if n_tail_groups == 0 || proof.tail.len() != n_tail_groups {
        return Err("ring: tail length mismatch");
    }
    let tail_dom = level_domain(&main_stmt.domain, n);
    for (g, (vals, path)) in proof.tail.iter().enumerate() {
        if vals.len() != w_tail {
            return Err("ring: tail group width mismatch");
        }
        let leaf = MerkleTree::leaf_digest_of_batched(
            &tail_dom,
            1usize << params.k,
            w_tail,
            g * w_tail,
            vals,
        );
        MerkleTree::verify_batched_capped(
            &tail_dom,
            1usize << params.k,
            w_tail,
            g * w_tail,
            leaf,
            path,
            &proof.level_caps[n - 1],
        )
        .map_err(|_| "ring: tail path invalid")?;
    }
    if proof.tail[0].0[0] != proof.terminal_claim {
        return Err("ring: tail terminal entry mismatch");
    }
    // ---- 7. The BEEP layer's final check: the DEEP chain's accumulated
    //     weight against the fully revealed tail.
    if let Some(dv) = dv.as_ref() {
        let tail_values: Vec<Gf128> = proof
            .tail
            .iter()
            .flat_map(|(vals, _)| vals.iter().copied())
            .collect();
        dv.final_check(&tail_values)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deep::DeepParams;

    fn rg(rng: &mut impl rand::Rng) -> Gf128 {
        Gf128(rand::RngExt::random::<u128>(rng))
    }

    fn pack_random_bits(rng: &mut impl rand::Rng, rows: usize) -> (Vec<bool>, Vec<Gf128>) {
        use rand::RngExt;
        let bits: Vec<bool> = (0..rows * 128).map(|_| rng.random::<bool>()).collect();
        let bytes: Vec<u8> = bits.iter().map(|&b| b as u8).collect();
        let packed = magnetar_field::pack_table(&bytes);
        (bits, packed)
    }

    #[test]
    fn ring_roundtrip_and_tamper() {
        ring_case(PcsParams {
            k: 2,
            queries: 10,
            deep: DeepParams::off(),
            domain: "test-ring".into(),
        });
    }

    /// The same case on the BEEP path: the DEEP layer's answers, round
    /// messages, nonces, and the final tail check.
    #[test]
    fn ring_deep_roundtrip_and_tamper() {
        ring_case(PcsParams {
            k: 2,
            queries: 10,
            deep: DeepParams {
                samples: 3,
                bind_points: 2,
                fold_grind: crate::deep::Grind::bits(4),
                bind_grind: crate::deep::Grind::bits(2),
                query_grind: crate::deep::Grind::bits(4),
                target_bits: 128.0,
            },
            domain: "test-ring-deep".into(),
        });
        // Extra tamper classes on the DEEP layer itself (the base classes
        // are covered by `ring_case` via the shared prover path).
        use crate::deep::Grind;
        let mut rng = rand::rng();
        let params = PcsParams {
            k: 2,
            queries: 10,
            deep: DeepParams {
                samples: 3,
                bind_points: 2,
                fold_grind: Grind::bits(4),
                bind_grind: Grind::bits(2),
                query_grind: Grind::bits(4),
                target_bits: 128.0,
            },
            domain: "test-ring-deep".into(),
        };
        let n = 4;
        let (bits, packed) = pack_random_bits(&mut rng, 1 << n);
        let r_a: Vec<Gf128> = (0..n).map(|_| rg(&mut rng)).collect();
        let r_b: [Gf128; 7] = std::array::from_fn(|_| rg(&mut rng));
        let eq_a = magnetar_field::EqBits::build(&r_a).values;
        let mut y = Gf128(0);
        for u in 0..(1 << n) {
            for b in 0..128usize {
                let b_bits: Vec<bool> = (0..7).map(|j| (b >> j) & 1 == 1).collect();
                let eb = magnetar_field::eq_table(&r_b, &b_bits);
                y += magnetar_field::mul(
                    eq_a[u],
                    magnetar_field::mul(eb, Gf128(bits[u * 128 + b] as u128)),
                );
            }
        }
        let (main_cw, main_tree, stmt) = crate::eval::commit_table(&params, &packed);
        let mut t = Transcript::new("ring", &[b"t"]);
        let proof = prove_ring_switch(
            &params, &main_cw, &main_tree, &packed, &r_a, &r_b, y, &mut t,
        );
        // A lied DEEP answer must fail the final check.
        let mut p = proof.clone();
        p.deep.as_mut().unwrap().answers[0][0][1] += Gf128(1);
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &p, &mut tv).is_err());
        // A lied DEEP round message must fail the final check.
        let mut p = proof.clone();
        p.deep.as_mut().unwrap().rounds[0][0][0] += Gf128(1);
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &p, &mut tv).is_err());
        // A wrong fold-grind nonce must fail.
        let mut p = proof.clone();
        p.deep.as_mut().unwrap().nonces[0] += 1;
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &p, &mut tv).is_err());
        // A wrong query-grind nonce must fail.
        let mut p = proof.clone();
        p.query_nonce += 1;
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &p, &mut tv).is_err());
        // A lied bind answer must fail.
        let mut p = proof.clone();
        p.deep.as_mut().unwrap().bind_answers[0][0] += Gf128(1);
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &p, &mut tv).is_err());
    }

    /// One full ring-switch case at `params`, with the standard tamper
    /// classes.
    fn ring_case(params: PcsParams) {
        use magnetar_field::eq_table;

        let mut rng = rand::rng();
        let n = 4;
        let (bits, packed) = pack_random_bits(&mut rng, 1 << n);
        // Random claim point.
        let r_a: Vec<Gf128> = (0..n).map(|_| rg(&mut rng)).collect();
        let r_b: [Gf128; 7] = std::array::from_fn(|_| rg(&mut rng));
        // Compute w-hat(r) = Σ_{u,b} eq(r_a,u) eq(r_b,b) w(u,b).
        let eq_a = magnetar_field::EqBits::build(&r_a).values;
        let mut y = Gf128(0);
        for u in 0..(1 << n) {
            for b in 0..128usize {
                let b_bits: Vec<bool> = (0..7).map(|j| (b >> j) & 1 == 1).collect();
                let eb = eq_table(&r_b, &b_bits);
                y += magnetar_field::mul(
                    eq_a[u],
                    magnetar_field::mul(eb, Gf128(bits[u * 128 + b] as u128)),
                );
            }
        }
        // Commit the packed table.
        let (main_cw, main_tree, stmt) = crate::eval::commit_table(&params, &packed);
        let mut t = Transcript::new("ring", &[b"t"]);
        let proof = prove_ring_switch(
            &params, &main_cw, &main_tree, &packed, &r_a, &r_b, y, &mut t,
        );
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &proof, &mut tv).is_ok());
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(
            verify_ring_switch(&stmt, &params, &r_a, &r_b, y + Gf128(1), &proof, &mut tv).is_err()
        );
        // Tampered terminal.
        let mut p = proof.clone();
        p.terminal_claim += Gf128(1);
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &p, &mut tv).is_err());
        // Tampered partial (breaks the recombination).
        let mut p = proof.clone();
        p.partials[0] += Gf128(1);
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &p, &mut tv).is_err());
        // Tampered query fold value.
        let mut p = proof.clone();
        p.queries[0].levels[0].a += Gf128(1);
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &p, &mut tv).is_err());
        // Tampered level root.
        let mut p = proof.clone();
        p.level_caps[0][0][0] ^= 0xFF;
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &p, &mut tv).is_err());
        // Tampered round message.
        let mut p = proof.clone();
        p.rounds[0][1] += Gf128(1);
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &p, &mut tv).is_err());
        // Tampered tail entry.
        let mut p = proof.clone();
        p.tail[1].0[0] += Gf128(1);
        let mut tv = Transcript::new("ring", &[b"t"]);
        assert!(verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &p, &mut tv).is_err());
    }

    /// The core DP24 identity, checked end-to-end through the real
    /// prover: the sum-check over `P × A` must close at exactly
    /// `fold(s, eq(ρ,·))`, and the chain's tail must be `P̂(r̃)`.
    #[test]
    fn ring_honest_identity() {
        use crate::eval::commit_table;
        let mut rng = rand::rng();
        let params = PcsParams {
            k: 1,
            queries: 4,
            deep: DeepParams::off(),
            domain: "test-ring-id".into(),
        };
        let n = 5;
        let (_bits, packed) = pack_random_bits(&mut rng, 1 << n);
        let r_a: Vec<Gf128> = (0..n).map(|_| rg(&mut rng)).collect();
        let r_b: [Gf128; 7] = std::array::from_fn(|_| rg(&mut rng));
        // y via the dense definition.
        let eq_a = magnetar_field::EqBits::build(&r_a).values;
        let c = eq_coefficients(&r_b);
        let mut y = ZERO;
        for u in 0..(1 << n) {
            let mut cw = ZERO;
            for b in 0..128 {
                if (packed[u].0 >> b) & 1 == 1 {
                    cw += c[b];
                }
            }
            y += mul(eq_a[u], cw);
        }
        let (main_cw, main_tree, stmt) = commit_table(&params, &packed);
        let mut t = Transcript::new("ring-id", &[b"t"]);
        let proof = prove_ring_switch(
            &params, &main_cw, &main_tree, &packed, &r_a, &r_b, y, &mut t,
        );
        // The partials must equal the per-plane MLE evaluations.
        for b in 0..128usize {
            let mut want = ZERO;
            for u in 0..(1 << n) {
                if (packed[u].0 >> b) & 1 == 1 {
                    want += eq_a[u];
                }
            }
            assert_eq!(proof.partials[b], want, "partial {b}");
        }
        // The honest identity holds end-to-end: the verifier replays the
        // rounds (including the terminal identity with the tensor-eval
        // public factor) and checks the fold chain.
        let mut tv = Transcript::new("ring-id", &[b"t"]);
        assert!(
            verify_ring_switch(&stmt, &params, &r_a, &r_b, y, &proof, &mut tv).is_ok(),
            "honest proof must verify"
        );
    }
}
