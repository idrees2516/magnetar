//! The **linear-in-T provers** for the memory-checking sum-checks (the
//! paper's §4.4 prover-work claim: "the prover's cost is linear in T").
//!
//! The dense engine materializes the joint `(k, o, j)` cube —
//! `O(2^{a+ell+n})` words per factor — which dominated the reference
//! prover's time and memory (docs/BENCHMARKS.md item 1). These provers
//! compute the **same round messages** (byte-identical, cross-validated
//! by tests) by enumerating the trace **cycle by cycle** and exploiting
//! the two structural facts of the memory-checking summands:
//!
//! 1. **The one-hot kill.** The address factors are one-hot per cycle:
//!    `ra(k, j) = Π_i e_{q_i(j)}(k^{(i)})`, so the MLE of the full
//!    address at a partially bound point is the per-cycle product
//!    `Π_β (1 + c_β + q_β(j))` — and summing over the unbound address
//!    bits selects the addressed cell. Every address round costs `O(1)`
//!    per cycle (two cell lookups: the round bit at 0/1), never `O(2^a)`.
//! 2. **The prefix-XOR cumulative sum.** The reconstruction identity
//!    `Val = M0 + Σ_{j'<j} LT(j',j)·wfa·Inc` couples cycles only
//!    through the *same-address* running XOR of the increments — an
//!    `O(T)` scan with a per-address-suffix accumulator, never the
//!    `O(T²)` pair enumeration and never the `K·L·T` history table.
//!
//! ## The port sum-check, phase by phase
//!
//! The statement (paper §4.4, the read/write value identities):
//! `Σ_{k,o,j} eq(r_val,o)·eq(r_cycle,j)·ra(k,j)·Val(k,o,j) = claim`,
//! with the joint layout `k | o | j` bound in increasing order, where
//! `Val`'s MLE is given by the algebraic identity above (valid at every
//! point, not just Boolean ones, because the summed result is
//! multilinear in the free variables).
//!
//! * **k-rounds** — at `k_t = X` the one-hot kill leaves, per cycle,
//!   `eq_c(j)·RAEQ(j)·((1+q_t(j))+X)·V(X,j)` where `V` is `Val` at the
//!   (mixed) addressed cell: its `M0` part is two lookups into the
//!   address-folded, value-pre-folded initial memory `M0v`; its `Inc`
//!   part is the same-address prefix sum of the value-pre-folded
//!   increments `INCv`, keyed by the address bits not yet bound.
//! * **o-rounds** — `k` is bound: `RAw(j)` and `WFAw(j')` are per-cycle
//!   scalars; the `LT`-coupled sum becomes the suffix sum
//!   `LTW(j') = Σ_j LT(j',j)·W(j)` (computed once); each round folds the
//!   small value tables and the increment columns.
//! * **j-rounds** — everything is a `T`-vector (`eq_c`, `RAw`, the
//!   prefix-XOR `CUM`); the rounds fold them pairwise.
//!
//! The emitted round messages, terminal claims, and transcript schedule
//! are identical to the dense prover's — the verifier is unchanged.

use crate::twist::PortRun;
use crate::{AddressComponent, TwistInstance};
use magnetar_field::{bind_var, mul, par_bind_var, Gf128, ONE, ZERO};
use magnetar_hash::Transcript;
use rayon::prelude::*;

// ---------------------------------------------------------------------------
// The parallel-dispatch discipline (zisk's "rayon everywhere" memory
// counters): every per-cycle loop below either (a) reduces a per-cycle
// contribution into a fixed-width accumulator — GF(2^128) `+` is XOR, so a
// chunked reduction is bit-identical to the sequential sum regardless of
// scheduling — or (b) is a running (insert, read) accumulation over time,
// which runs as the **two-pass address-sharded scan**: pass A tallies each
// chunk's per-key insert totals (parallel), a tiny sequential base scan
// turns them into per-chunk accumulator bases, and pass B replays each
// chunk with the original in-order semantics on top of its base (parallel,
// disjoint chunks). Every chunk sees exactly the inserts the sequential
// scan would have in its accumulator at that point — the emitted round
// messages are byte-identical, so the verifier is unchanged.
// ---------------------------------------------------------------------------

/// Cycles below this run the sequential kernels: per-cycle work is a
/// handful of CLMULs, so below ~2k positions the rayon dispatch overhead
/// dominates.
const CYCLE_PAR_THRESHOLD: usize = 2048;

/// The per-cycle chunk boundaries — one chunk per worker, `[(lo, hi)]`.
#[inline]
fn cycle_ranges(cycles: usize) -> Vec<(usize, usize)> {
    if cycles < CYCLE_PAR_THRESHOLD {
        return vec![(0, cycles)];
    }
    let n = rayon::current_num_threads().max(1).min(cycles);
    (0..n)
        .map(|c| (c * cycles / n, (c + 1) * cycles / n))
        .collect()
}

/// `eq(c, b) = 1 + c + b` for a Boolean `b` (branch-free, char 2).
#[inline]
fn eqb(c: Gf128, bit: bool) -> Gf128 {
    c + Gf128(bit as u128) + ONE
}

/// The LENIENT per-cycle address trace: cycles with zero or multiple
/// hot bits (a malformed component — the tamper tests' shape) resolve to
/// the first hot address or 0, so provers never panic on bad witnesses;
/// the soundness layers reject the resulting proofs.
pub fn addr_bits_lenient(comps: &[AddressComponent]) -> Vec<usize> {
    let ad = comps[0].addr_vars;
    let n = comps[0].cycle_vars;
    let cycles = 1usize << n;
    let mut out = vec![0usize; cycles];
    for (i, comp) in comps.iter().enumerate() {
        let av = comp.addr_vars;
        for j in 0..cycles {
            let base = j << av;
            for k in 0..(1usize << av) {
                if comp.table[base + k] == ONE {
                    out[j] |= k << (i * ad);
                    break;
                }
            }
        }
    }
    out
}

/// A per-cycle address trace: the full address bits of one port,
/// extracted from the one-hot components (`O(K^{1/d}·T)`).
pub fn addr_bits(comps: &[AddressComponent]) -> Vec<usize> {
    let ad = comps[0].addr_vars;
    let n = comps[0].cycle_vars;
    let cycles = 1usize << n;
    let mut out = vec![0usize; cycles];
    for (i, comp) in comps.iter().enumerate() {
        let av = comp.addr_vars;
        for j in 0..cycles {
            let base = j << av;
            let mut found = None;
            for k in 0..(1usize << av) {
                if comp.table[base + k] == ONE {
                    found = Some(k);
                    break;
                }
            }
            let k = found.expect("honest witness: one-hot address component");
            out[j] |= k << (i * ad);
        }
    }
    out
}

/// The shared per-instance precomputation of one BinaryTwist instance:
/// the value-pre-folded increments and initial memory, the write address
/// trace (every port's `Val` references the same write address), the
/// cycle-point eq table, and the **packed increment words** — one per
/// cycle, bit `o` = `Inc(u, o)` — the select-fold representation the
/// o-rounds read (the increments are bits, so every eq-weighted fold is
/// a select over the packed word, never a `T·2^ell`-table CLMUL pass).
pub struct TwistShared {
    /// `INCv(j) = Înc(r_val, j)` — the increments value-pre-folded.
    pub inc_v: Vec<Gf128>,
    /// `M0v(k) = M̂0(k, r_val)` — the initial memory value-pre-folded.
    pub m0_v: Vec<Gf128>,
    /// The write address bits per cycle.
    pub w_addr: Vec<usize>,
    /// `eq(r_cycle, j)`.
    pub eq_c: Vec<Gf128>,
    /// `W(u) = Σ_o Inc(u, o)·2^o` — the packed per-cycle increment bits
    /// (`ell ≤ 128`).
    pub inc_packed: Vec<u128>,
}

impl TwistShared {
    pub fn new(inst: &TwistInstance, w_addr: Vec<usize>, inc: &[Gf128]) -> Self {
        let (a, ell, n) = (inst.a, inst.ell, inst.n);
        let cycles = 1usize << n;
        let bits = 1usize << ell;
        assert!(
            ell <= 128,
            "the packed-inc select-fold packs ell <= 128 value bits"
        );
        let mut inc_v = inc.to_vec();
        // inc layout: bit low (ell), cycle high (n) — fold the ell low
        // bits at r_val (the fold position stays 0 as bits slide down).
        for b in 0..ell {
            par_bind_var(&mut inc_v, 0, inst.r_val[b]);
        }
        let mut m0_v = inst.m0.clone();
        // m0 layout: address low (a), bit high (ell) — the o-bit b sits
        // at position a (sliding down after each fold).
        for b in 0..ell {
            par_bind_var(&mut m0_v, a, inst.r_val[b]);
        }
        debug_assert_eq!(inc_v.len(), cycles);
        debug_assert_eq!(m0_v.len(), 1 << a);
        // The packed per-cycle increment words — one pass, bit tests only.
        let mut inc_packed = vec![0u128; cycles];
        for u in 0..cycles {
            let mut w = 0u128;
            for o in 0..bits {
                let v = inc[o | (u << ell)];
                debug_assert!(
                    v == ZERO || v == ONE,
                    "the twist increments must be bit-valued"
                );
                if v == ONE {
                    w |= 1u128 << o;
                }
            }
            inc_packed[u] = w;
        }
        TwistShared {
            inc_v,
            m0_v,
            w_addr,
            eq_c: magnetar_field::EqBits::build(&inst.r_cycle).values,
            inc_packed,
        }
    }
}

/// The suffix sums `Σ_{j>jp} v[j]` (strict) or `Σ_{j≥jp} v[j]`
/// (inclusive) — the `LT`-weighted row of the less-than table in `O(T)`.
/// The chunked parallel prefix/suffix scan (GF(2^128) `+` is XOR, so the
/// chunk locals + a base pass reproduce the sequential scan exactly).
pub fn suffix_sums(v: &[Gf128], inclusive: bool) -> Vec<Gf128> {
    let n = v.len();
    let mut out = vec![ZERO; n];
    if n < CYCLE_PAR_THRESHOLD {
        let mut run = ZERO;
        for jp in (0..n).rev() {
            if inclusive {
                run += v[jp];
            }
            out[jp] = run;
            if !inclusive {
                run += v[jp];
            }
        }
        return out;
    }
    // Chunk locals: each chunk's own running suffix (in time-reversed
    // order), plus its total for the base pass.
    let ranges = cycle_ranges(n);
    let locals: Vec<(Vec<Gf128>, Gf128)> = ranges
        .par_iter()
        .map(|&(lo, hi)| {
            let mut l = vec![ZERO; hi - lo];
            let mut run = ZERO;
            let mut total = ZERO;
            for jp in (lo..hi).rev() {
                if inclusive {
                    run += v[jp];
                }
                l[hi - 1 - jp] = run;
                if !inclusive {
                    run += v[jp];
                }
                total += v[jp];
            }
            // `l` is stored in forward order (index i ↔ cycle lo + i).
            l.reverse();
            (l, total)
        })
        .collect();
    // The base pass + the parallel add: chunk c's base is the XOR of
    // every LATER chunk's totals.
    let mut base = ZERO;
    for c in (0..ranges.len()).rev() {
        let (lo, hi) = ranges[c];
        let b = base;
        for (i, o) in out[lo..hi].iter_mut().enumerate() {
            *o = b + locals[c].0[i];
        }
        base += locals[c].1;
    }
    out
}

/// One k-round's sequential kernel over cycles `[lo, hi)` on a GIVEN
/// accumulator (the chunk's base): the original in-order
/// insert→read→accumulate body, factored so the two-pass scan and the
/// single-chunk path share it verbatim. Returns the round-message
/// contributions `[c0, c1, c2]`.
#[allow(clippy::too_many_arguments)]
fn port_k_chunk(
    lo: usize,
    hi: usize,
    acc0: &mut [Gf128],
    acc1: &mut [Gf128],
    shared: &TwistShared,
    r_addr: &[usize],
    raeq: &[Gf128],
    wfaeq: &[Gf128],
    inc_v: &[Gf128],
    m0_v: &[Gf128],
    inclusive: bool,
    bit: usize,
    shift: usize,
) -> [Gf128; 3] {
    let eq_c = &shared.eq_c;
    let mut c0 = ZERO;
    let mut c1 = ZERO;
    let mut c2 = ZERO;
    for u in lo..hi {
        let qu = r_addr[u];
        let wu = shared.w_addr[u];
        // Insert the current cycle's write contribution:
        // C(j') = WFAEQ·((1+wq_bit) + X)·INCv → (C0, C1).
        let insert = |acc0: &mut [Gf128], acc1: &mut [Gf128]| {
            let key = wu >> shift;
            let base = mul(wfaeq[u], inc_v[u]);
            acc0[key] += mul(ONE + Gf128(((wu >> bit) & 1) as u128), base);
            acc1[key] += base;
        };
        if inclusive {
            insert(acc0, acc1);
        }
        let s0 = acc0[qu >> shift];
        let s1 = acc1[qu >> shift];
        if !inclusive {
            insert(acc0, acc1);
        }
        // RA's round factor: ((1+q_bit) + X)·eq_c·RAEQ.
        let a_j = mul(
            mul(eq_c[u], raeq[u]),
            ONE + Gf128(((qu >> bit) & 1) as u128),
        );
        let b_j = mul(eq_c[u], raeq[u]);
        // Val's round factor at the addressed (mixed) cell:
        // V(X) = (m00 + X·(m00+m01)) + (s0 + X·s1).
        let m00 = m0_v[(qu >> shift) << 1];
        let m01 = m0_v[((qu >> shift) << 1) | 1];
        let v0 = m00 + s0;
        let v1 = (m00 + m01) + s1;
        c0 += mul(a_j, v0);
        c1 += mul(a_j, v1) + mul(b_j, v0);
        c2 += mul(b_j, v1);
    }
    [c0, c1, c2]
}

/// One j-round pair position `i`'s contribution to the round message:
/// each factor's MLE in the round variable is `v0 + X·(v0+v1)`, and the
/// triple product's four X-coefficients accumulate by XOR.
#[inline]
fn port_j_pair(eqt: &[Gf128], rawt: &[Gf128], cumt: &[Gf128], i: usize, coeffs: &mut [Gf128; 4]) {
    let e0 = eqt[i << 1];
    let e1 = eqt[(i << 1) | 1];
    let es = e0 + e1;
    let r0 = rawt[i << 1];
    let r1 = rawt[(i << 1) | 1];
    let rs = r0 + r1;
    let v0 = cumt[i << 1];
    let v1 = cumt[(i << 1) | 1];
    let vs = v0 + v1;
    coeffs[0] += mul(mul(e0, r0), v0);
    coeffs[1] += mul(mul(es, r0), v0) + mul(mul(e0, rs), v0) + mul(mul(e0, r0), vs);
    coeffs[2] += mul(mul(es, rs), v0) + mul(mul(es, r0), vs) + mul(mul(e0, rs), vs);
    coeffs[3] += mul(mul(es, rs), vs);
}

/// The linear port sum-check (read or write shape). Emits round messages
/// byte-identical to the dense engine's for the same statement.
///
/// * `read_comps` — the port's address components (the `ra` factor).
/// * `inclusive` — `false` for reads (`Val`, strict `LT`), `true` for
///   the write (`Val + Inc`, inclusive `LT`).
#[allow(clippy::too_many_arguments)]
pub fn prove_port_linear(
    inst: &TwistInstance,
    shared: &TwistShared,
    read_comps: &[AddressComponent],
    claim: Gf128,
    inclusive: bool,
    label: &str,
    t: &mut Transcript,
) -> PortRun {
    let (a, ell, n) = (inst.a, inst.ell, inst.n);
    let cycles = 1usize << n;
    let joint_vars = a + ell + n;
    let r_addr = addr_bits(read_comps);
    let eq_c = &shared.eq_c;
    let inc_v = &shared.inc_v;
    let mut m0_v = shared.m0_v.clone();
    // Per-cycle address weights (start at ONE; each k-round folds).
    let mut raeq = vec![ONE; cycles];
    let mut wfaeq = vec![ONE; cycles];
    let mut rounds: Vec<Vec<Gf128>> = Vec::with_capacity(joint_vars);
    let mut challenges: Vec<Gf128> = Vec::with_capacity(joint_vars);

    let absorb = |t: &mut Transcript, coeffs: &[Gf128; 4]| -> Gf128 {
        let mut buf = Vec::with_capacity(4 * 16);
        for c in coeffs {
            buf.extend_from_slice(&magnetar_hash::fe_to_bytes(*c));
        }
        t.absorb_bytes(label, &buf);
        t.challenge_field(label)
    };

    // ---- k-rounds: the one-hot kill + the same-address prefix sums. ----
    struct Pt {
        label: &'static str,
        start: std::time::Instant,
    }
    impl Pt {
        fn new(label: &'static str) -> Self {
            Pt {
                label,
                start: std::time::Instant::now(),
            }
        }
    }
    impl Drop for Pt {
        fn drop(&mut self) {
            if std::env::var("MAGNETAR_TIME").is_ok() {
                eprintln!(
                    "[time] {:<24} {:>9.1} ms",
                    self.label,
                    self.start.elapsed().as_secs_f64() * 1e3
                );
            }
        }
    }
    let _pt_k = Pt::new("port-k-rounds");
    // The two-pass address-sharded scan (see the module header): pass A
    // tallies each chunk's per-key insert totals in parallel, the base scan
    // turns them into per-chunk accumulator bases, and pass B replays each
    // chunk with the original insert/read ordering on top of its base. The
    // per-chunk round-message contributions XOR-reduce — byte-identical to
    // the sequential scan.
    let k_ranges = cycle_ranges(cycles);
    for bit in 0..a {
        let shift = bit + 1;
        let suff_space = 1usize << (a - shift);
        let mut coeffs = [ZERO; 4];
        if k_ranges.len() == 1 {
            // The sequential kernel — also the small-T path (the chunk's
            // base is the zero accumulator).
            let (lo, hi) = k_ranges[0];
            let mut acc0 = vec![ZERO; suff_space];
            let mut acc1 = vec![ZERO; suff_space];
            let ck = port_k_chunk(
                lo, hi, &mut acc0, &mut acc1, shared, &r_addr, &raeq, &wfaeq, inc_v, &m0_v,
                inclusive, bit, shift,
            );
            coeffs[0] += ck[0];
            coeffs[1] += ck[1];
            coeffs[2] += ck[2];
        } else {
            // Pass A (parallel): the per-chunk per-key insert totals.
            let ins: Vec<(Vec<Gf128>, Vec<Gf128>)> = k_ranges
                .par_iter()
                .map(|&(lo, hi)| {
                    let mut t0 = vec![ZERO; suff_space];
                    let mut t1 = vec![ZERO; suff_space];
                    for u in lo..hi {
                        let key = shared.w_addr[u] >> shift;
                        let base = mul(wfaeq[u], inc_v[u]);
                        t0[key] += mul(ONE + Gf128(((shared.w_addr[u] >> bit) & 1) as u128), base);
                        t1[key] += base;
                    }
                    (t0, t1)
                })
                .collect();
            // The base scan (sequential, O(chunks × keys)): chunk c's
            // accumulator starts at the XOR of every EARLIER chunk's
            // totals — exactly the sequential scan's state at the chunk
            // boundary (pushed BEFORE the chunk's own totals).
            let mut bases: Vec<(Vec<Gf128>, Vec<Gf128>)> = Vec::with_capacity(ins.len());
            let mut acc0 = vec![ZERO; suff_space];
            let mut acc1 = vec![ZERO; suff_space];
            for (t0, t1) in &ins {
                bases.push((acc0.clone(), acc1.clone()));
                for k in 0..suff_space {
                    acc0[k] += t0[k];
                    acc1[k] += t1[k];
                }
            }
            // Pass B (parallel): replay each chunk in order on its base.
            let parts: Vec<[Gf128; 3]> = k_ranges
                .par_iter()
                .zip(&bases)
                .map(|(&(lo, hi), (b0, b1))| {
                    let mut acc0 = b0.clone();
                    let mut acc1 = b1.clone();
                    port_k_chunk(
                        lo, hi, &mut acc0, &mut acc1, shared, &r_addr, &raeq, &wfaeq, inc_v, &m0_v,
                        inclusive, bit, shift,
                    )
                })
                .collect();
            for p in parts {
                coeffs[0] += p[0];
                coeffs[1] += p[1];
                coeffs[2] += p[2];
            }
        }
        if rounds.is_empty() {
            debug_assert_eq!(
                coeffs[1] + coeffs[2] + coeffs[3],
                claim,
                "linear port prover round 0 must sum to the claim"
            );
        }
        let c = absorb(&mut *t, &coeffs);
        rounds.push(coeffs.to_vec());
        challenges.push(c);
        // Fold the per-cycle weights (elementwise per cycle index; the
        // zipped chunk splits stay aligned on both weight tables).
        if k_ranges.len() > 1 {
            let chunk = (cycles / (rayon::current_num_threads().max(1) * 4)).clamp(512, cycles);
            raeq.par_chunks_mut(chunk)
                .zip(wfaeq.par_chunks_mut(chunk))
                .enumerate()
                .for_each(|(ci, (re, wf))| {
                    for i in 0..re.len() {
                        let u = ci * chunk + i;
                        re[i] = mul(re[i], eqb(c, (r_addr[u] >> bit) & 1 == 1));
                        wf[i] = mul(wf[i], eqb(c, (shared.w_addr[u] >> bit) & 1 == 1));
                    }
                });
        } else {
            for u in 0..cycles {
                raeq[u] = mul(raeq[u], eqb(c, (r_addr[u] >> bit) & 1 == 1));
                wfaeq[u] = mul(wfaeq[u], eqb(c, (shared.w_addr[u] >> bit) & 1 == 1));
            }
        }
        bind_var(&mut m0_v, 0, c);
    }

    drop(_pt_k);
    // ---- the post-k per-cycle state. ----
    let raw = raeq.clone(); // RA-MLE(r_k, j)
    let par_w = k_ranges.len() > 1;
    let w: Vec<Gf128> = if par_w {
        eq_c.par_iter()
            .zip(raw.par_iter())
            .map(|(&e, &r)| mul(e, r))
            .collect()
    } else {
        eq_c.iter()
            .zip(raw.iter())
            .map(|(&e, &r)| mul(e, r))
            .collect()
    };
    let sj: Gf128 = w.iter().copied().sum();
    // M0k = M̂0(r_k, o): fold the full initial memory's address part —
    // the value row the o-rounds weight per round.
    let mut m0v = inst.m0.clone();
    for &c in &challenges[..a] {
        par_bind_var(&mut m0v, 0, c);
    }
    debug_assert_eq!(m0v.len(), 1 << ell);
    // LTW(j') = Σ_j LT(j',j)·W(j) — the suffix sums of W.
    let ltw = suffix_sums(&w, inclusive);

    // ---- o-rounds: the packed-inc select-fold. ----
    // The increment table is **bit-valued**, so instead of folding the
    // `T·2^ell` table (a CLMUL pass per round), the eq-weighted sums are
    // taken against the per-value-bit **masked dots**
    // `D_o = Σ_{u: Inc bit o set} P[u]` (P = WFAEQ∘LTW, constant across
    // the whole o-phase) — one select pass per port run. Every round's
    // message is then `O(2^ell)` field ops: the round weight
    // `wt[o] = hist[o]·eq_rest[o >> (b+1)]` (the challenge fold history
    // times the r_val suffix table) multiplies `D_o` and the initial
    // memory row `M0v[o]` — the per-cycle `I0/I1` tables and the
    // `T·2^rem` folds are gone. The messages are byte-identical (the
    // same polynomial, regrouped; addition is order-free in char 2).
    let _pt_o = Pt::new("port-o-rounds");
    let bits = 1usize << ell;
    let mut d_o = vec![ZERO; bits];
    {
        // P[u] = WFAEQ[u]·LTW[u] — the write-address × less-than weight;
        // per-cycle dots chunk-reduce (the XOR merge is order-free).
        if par_w {
            let d_parts: Vec<Vec<Gf128>> = k_ranges
                .par_iter()
                .map(|&(lo, hi)| {
                    let mut d = vec![ZERO; bits];
                    for u in lo..hi {
                        let p = mul(wfaeq[u], ltw[u]);
                        if p == ZERO {
                            continue;
                        }
                        let mut word = shared.inc_packed[u];
                        while word != 0 {
                            d[word.trailing_zeros() as usize] += p;
                            word &= word - 1;
                        }
                    }
                    d
                })
                .collect();
            for d in &d_parts {
                for (o, &x) in d.iter().enumerate() {
                    d_o[o] += x;
                }
            }
        } else {
            for u in 0..cycles {
                let p = mul(wfaeq[u], ltw[u]);
                if p == ZERO {
                    continue;
                }
                let mut word = shared.inc_packed[u];
                while word != 0 {
                    d_o[word.trailing_zeros() as usize] += p;
                    word &= word - 1;
                }
            }
        }
    }
    // hist[o] = Π_{i<b} eq(d_i, o_i) — the o-fold challenge history.
    let mut hist = vec![ONE; bits];
    let mut eqv = ONE;
    for b in 0..ell {
        let eq_rest = magnetar_field::EqBits::build(&inst.r_val[b + 1..]).values;
        // The weighted sums: s0/s1 (the M0 row at o_b = 0/1) and the
        // cval/dval increments parts (o_b = 0 / both halves).
        let mut s0 = ZERO;
        let mut s1 = ZERO;
        let mut cpart = ZERO;
        let mut dpart = ZERO;
        for o in 0..bits {
            let wt = mul(hist[o], eq_rest[o >> (b + 1)]);
            let mv = mul(wt, m0v[o]);
            let dv = mul(wt, d_o[o]);
            if (o >> b) & 1 == 0 {
                s0 += mv;
                cpart += dv;
            } else {
                s1 += mv;
            }
            dpart += dv;
        }
        // C = SJ·s0 + Σ WI·LTW·I0 (the o_b=0 value); D = SJ·(s0+s1) +
        // Σ WI·LTW·(I0+I1) (the MLE's X coefficient — value(0)+value(1)).
        let cval = mul(sj, s0) + cpart;
        let dval = mul(sj, s0 + s1) + dpart;
        let a_const = ONE + inst.r_val[b];
        let coeffs = [
            mul(eqv, mul(a_const, cval)),
            mul(eqv, mul(a_const, dval) + cval),
            mul(eqv, dval),
            ZERO,
        ];
        let d = absorb(&mut *t, &coeffs);
        rounds.push(coeffs.to_vec());
        challenges.push(d);
        eqv = mul(eqv, ONE + inst.r_val[b] + d);
        let (f0, f1) = (ONE + d, d);
        for o in 0..bits {
            hist[o] = mul(hist[o], if (o >> b) & 1 == 1 { f1 } else { f0 });
        }
    }

    drop(_pt_o);
    // ---- the post-o state. ----
    // eqf = eq(r_val, r_v); m0s = M̂0(r_k, r_v) = Σ_o hist[o]·M0v[o];
    // inc_final(u) = Σ_{o: packed bit} hist[o] — the fully o-folded
    // increment row, materialized per cycle by select over the packed
    // word (the j-rounds' CUM scan consumes it).
    let eqf = eqv;
    let mut m0s = ZERO;
    for o in 0..bits {
        m0s += mul(hist[o], m0v[o]);
    }
    let inc_final: Vec<Gf128> = if par_w {
        shared
            .inc_packed
            .par_iter()
            .map(|&word| {
                let mut acc = ZERO;
                let mut w = word;
                while w != 0 {
                    acc += hist[w.trailing_zeros() as usize];
                    w &= w - 1;
                }
                acc
            })
            .collect()
    } else {
        shared
            .inc_packed
            .iter()
            .map(|&word| {
                let mut acc = ZERO;
                let mut w = word;
                while w != 0 {
                    acc += hist[w.trailing_zeros() as usize];
                    w &= w - 1;
                }
                acc
            })
            .collect()
    };
    // ---- j-rounds: everything is a T-vector. ----
    let _pt_j = Pt::new("port-j-rounds");
    // CUM(j) = M̂0(r_k,r_v) + Σ_{j'<j(≤)} WFAw(j')·Înc(r_v, j') — the
    // chunked prefix scan: each chunk computes its local running XOR,
    // the chunk totals give every chunk's base, and the parallel pass
    // adds `m0s + base` onto each chunk's local prefix (identical to the
    // sequential scan's running accumulator at every cycle).
    let mut cum = vec![ZERO; cycles];
    if par_w {
        let locals: Vec<Vec<Gf128>> = k_ranges
            .par_iter()
            .map(|&(lo, hi)| {
                let mut l = vec![ZERO; hi - lo];
                let mut run = ZERO;
                for (i, u) in (lo..hi).enumerate() {
                    let wiv = mul(wfaeq[u], inc_final[u]);
                    if inclusive {
                        run += wiv;
                    }
                    l[i] = run;
                    if !inclusive {
                        run += wiv;
                    }
                }
                l
            })
            .collect();
        let mut base = ZERO;
        for (c, &(lo, hi)) in k_ranges.iter().enumerate() {
            let b = base + m0s;
            for (i, v) in cum[lo..hi].iter_mut().enumerate() {
                *v = b + locals[c][i];
            }
            // This chunk's full contribution to the next base (the
            // inclusive prefix at its last cycle).
            let last = locals[c][hi - lo - 1];
            if !inclusive {
                // base += the whole chunk's local strict-total
                // (xor(wiv[lo..hi-1)) = `last`) plus the final cycle's
                // wiv — i.e. xor(wiv[lo..hi)).
                base += last + mul(wfaeq[hi - 1], inc_final[hi - 1]);
            } else {
                base += last;
            }
        }
    } else {
        let mut run = ZERO;
        for u in 0..cycles {
            let wiv = mul(wfaeq[u], inc_final[u]);
            if inclusive {
                run += wiv;
            }
            cum[u] = m0s + run;
            if !inclusive {
                run += wiv;
            }
        }
    }
    let mut eqt = eq_c.clone();
    let mut rawt = raw;
    let mut cumt = cum;
    for _ in 0..n {
        let half = eqt.len() / 2;
        let mut coeffs = [ZERO; 4];
        if half >= CYCLE_PAR_THRESHOLD {
            // The pair loop chunk-reduces — every accumulator is an XOR
            // sum, so the parallel split is bit-identical.
            let chunk = (half / (rayon::current_num_threads().max(1) * 4)).clamp(512, half);
            let parts: Vec<[Gf128; 4]> = (0..half)
                .into_par_iter()
                .chunks(chunk)
                .map(|is| {
                    let mut cc = [ZERO; 4];
                    for i in is {
                        port_j_pair(&eqt, &rawt, &cumt, i, &mut cc);
                    }
                    cc
                })
                .collect();
            for p in parts {
                for k in 0..4 {
                    coeffs[k] += p[k];
                }
            }
        } else {
            for i in 0..half {
                port_j_pair(&eqt, &rawt, &cumt, i, &mut coeffs);
            }
        }
        for k in 0..4 {
            coeffs[k] = mul(eqf, coeffs[k]);
        }
        let e = absorb(&mut *t, &coeffs);
        rounds.push(coeffs.to_vec());
        challenges.push(e);
        bind_var(&mut eqt, 0, e);
        bind_var(&mut rawt, 0, e);
        bind_var(&mut cumt, 0, e);
    }

    drop(_pt_j);
    PortRun {
        rounds,
        r_joint: challenges,
        ra_claim: rawt[0],
        val_claim: cumt[0],
    }
}

// ---------------------------------------------------------------------------
// The linear bytecode-Shout Φ sum-check (discharge::prove_bus_shout's core).
// ---------------------------------------------------------------------------

use crate::claims::PcsPoint;
use crate::discharge::BusShoutSpec;

/// The linear Φ sum-check: `Σ_{k,o,j} Πcomps(k,j)·eq_v(o)·eq_c(j)·(α₀ +
/// w(o)·bus(o,k)) = claim` over the joint `(k | o | j)` layout, bound in
/// increasing order. `d = 1` (the single fetch component); the round
/// messages are byte-identical to the dense engine's.
///
/// Returns `(rounds, r_joint, component_claim)` where the component claim
/// is `comp-MLE(r_k, r_j)`.
pub fn prove_bus_phi_linear(
    spec: &BusShoutSpec,
    comp: &AddressComponent,
    alpha0: Gf128,
    gamma_bus: Gf128,
    gammas: &[Gf128],
    claim: Gf128,
    label: &str,
    t: &mut Transcript,
) -> (Vec<Vec<Gf128>>, Vec<Gf128>, PcsPoint) {
    let (a, ell, n) = (spec.a, spec.ell, spec.n);
    let cycles = 1usize << n;
    debug_assert_eq!(comp.addr_vars, a);
    debug_assert_eq!(comp.cycle_vars, n);
    let q = addr_bits(std::slice::from_ref(comp));
    let eq_c = magnetar_field::EqBits::build(&spec.r_cycle).values;
    let eq_v = magnetar_field::EqBits::build(&spec.r_val).values;
    // The bus weight table w(o).
    let mut w = vec![gamma_bus; 1usize << ell];
    for ((pos, width, _), &g) in spec.index_claims.iter().zip(gammas.iter()) {
        for o in *pos..(*pos + *width) {
            w[o] += g;
        }
    }
    // EQW(k) = Σ_o eq_v(o)·w(o)·bus(o, k) — the value-and-weight-folded
    // bus row, folded at the address challenges round by round.
    let mut eqw: Vec<Gf128> = (0..(1usize << a))
        .map(|k| {
            let mut acc = ZERO;
            for o in 0..(1usize << ell) {
                acc += mul(mul(eq_v[o], w[o]), spec.rom_bus[o | (k << ell)]);
            }
            acc
        })
        .collect();
    // The per-cycle address weight.
    let mut raeq = vec![ONE; cycles];
    let mut rounds: Vec<Vec<Gf128>> = Vec::with_capacity(a + ell + n);
    let mut challenges: Vec<Gf128> = Vec::with_capacity(a + ell + n);
    let ncoef = 6; // d + 5 with d = 1
    let absorb = |t: &mut Transcript, coeffs: &[Gf128; 6]| -> Gf128 {
        let mut buf = Vec::with_capacity(ncoef * 16);
        for c in coeffs {
            buf.extend_from_slice(&magnetar_hash::fe_to_bytes(*c));
        }
        t.absorb_bytes(label, &buf);
        t.challenge_field(label)
    };

    // ---- k-rounds: the one-hot kill against the folded bus row (the
    // per-cycle contributions chunk-reduce; the fold is elementwise). ----
    let ranges = cycle_ranges(cycles);
    for bit in 0..a {
        let shift = bit + 1;
        let mut coeffs = [ZERO; 6];
        if ranges.len() > 1 {
            let parts: Vec<[Gf128; 3]> = ranges
                .par_iter()
                .map(|&(lo, hi)| {
                    let mut cc = [ZERO; 3];
                    for u in lo..hi {
                        let qu = q[u];
                        let a_j = mul(
                            mul(eq_c[u], raeq[u]),
                            ONE + Gf128(((qu >> bit) & 1) as u128),
                        );
                        let b_j = mul(eq_c[u], raeq[u]);
                        let bw0 = eqw[(qu >> shift) << 1];
                        let bw1 = eqw[((qu >> shift) << 1) | 1];
                        let bws = bw0 + bw1;
                        cc[0] += mul(a_j, bw0) + mul(alpha0, a_j);
                        cc[1] += mul(a_j, bws) + mul(b_j, bw0) + mul(alpha0, b_j);
                        cc[2] += mul(b_j, bws);
                    }
                    cc
                })
                .collect();
            for p in parts {
                coeffs[0] += p[0];
                coeffs[1] += p[1];
                coeffs[2] += p[2];
            }
        } else {
            for u in 0..cycles {
                let qu = q[u];
                let a_j = mul(
                    mul(eq_c[u], raeq[u]),
                    ONE + Gf128(((qu >> bit) & 1) as u128),
                );
                let b_j = mul(eq_c[u], raeq[u]);
                let bw0 = eqw[(qu >> shift) << 1];
                let bw1 = eqw[((qu >> shift) << 1) | 1];
                let bws = bw0 + bw1;
                // (A + X·B)·(bw0 + X·bws) + α₀·(A + X·B).
                coeffs[0] += mul(a_j, bw0) + mul(alpha0, a_j);
                coeffs[1] += mul(a_j, bws) + mul(b_j, bw0) + mul(alpha0, b_j);
                coeffs[2] += mul(b_j, bws);
            }
        }
        if rounds.is_empty() {
            debug_assert_eq!(
                coeffs[1] + coeffs[2] + coeffs[3] + coeffs[4] + coeffs[5],
                claim,
                "bus phi round 0 must sum to the claim"
            );
        }
        let c = absorb(&mut *t, &coeffs);
        rounds.push(coeffs.to_vec());
        challenges.push(c);
        if ranges.len() > 1 {
            raeq.par_iter_mut().enumerate().for_each(|(u, r)| {
                *r = mul(*r, eqb(c, (q[u] >> bit) & 1 == 1));
            });
        } else {
            for u in 0..cycles {
                raeq[u] = mul(raeq[u], eqb(c, (q[u] >> bit) & 1 == 1));
            }
        }
        bind_var(&mut eqw, 0, c);
    }

    // ---- o-rounds: fold the (w, bus-r_k) pair against eq(r_val, ·). ----
    // busr(o) = bus-MLE(o, r_k); wt(o) = w(o).
    let mut busr = spec.rom_bus.clone();
    for &c in &challenges[..a] {
        bind_var(&mut busr, ell, c);
    }
    debug_assert_eq!(busr.len(), 1usize << ell);
    let raw = raeq.clone();
    let sj: Gf128 = eq_c.iter().zip(raw.iter()).map(|(&e, &r)| mul(e, r)).sum();
    let mut wv = w;
    let mut eqv = ONE;
    for b in 0..ell {
        let eq_rest = magnetar_field::EqBits::build(&spec.r_val[b + 1..]).values;
        // P0/P1/P2: the eq-weighted sums of w·bus at o_b = 0/1 and of the
        // pairwise X-coefficients (degree 3 in X: eq_v × w × bus).
        let mut p0 = ZERO;
        let mut p1 = ZERO;
        let mut p2 = ZERO;
        for (i, &e) in eq_rest.iter().enumerate() {
            let w0 = wv[i << 1];
            let w1 = wv[(i << 1) | 1];
            let b0 = busr[i << 1];
            let b1 = busr[(i << 1) | 1];
            let ws = w0 + w1;
            let bs = b0 + b1;
            p0 += mul(e, mul(w0, b0));
            p1 += mul(e, mul(w0, bs) + mul(ws, b0));
            p2 += mul(e, mul(ws, bs));
        }
        // α₀ term: eqv·(A + X)·SJ (Σ eq_rest = 1).
        let a_const = ONE + spec.r_val[b];
        let coeffs = [
            mul(
                eqv,
                mul(a_const, mul(sj, p0)) + mul(alpha0, mul(a_const, sj)),
            ),
            mul(
                eqv,
                mul(sj, p0) + mul(a_const, mul(sj, p1)) + mul(alpha0, sj),
            ),
            mul(eqv, mul(sj, p1) + mul(a_const, mul(sj, p2))),
            mul(eqv, mul(sj, p2)),
            ZERO,
            ZERO,
        ];
        let d = absorb(&mut *t, &coeffs);
        rounds.push(coeffs.to_vec());
        challenges.push(d);
        eqv = mul(eqv, ONE + spec.r_val[b] + d);
        bind_var(&mut wv, 0, d);
        bind_var(&mut busr, 0, d);
    }

    // ---- j-rounds: (e + X·es)(r + X·rs)·G. ----
    let eqf = eqv;
    let g_const = mul(eqf, alpha0 + mul(wv[0], busr[0]));
    let mut eqt = eq_c.clone();
    let mut rawt = raw;
    for _ in 0..n {
        let half = eqt.len() / 2;
        let mut coeffs = [ZERO; 6];
        if half >= CYCLE_PAR_THRESHOLD {
            let chunk = (half / (rayon::current_num_threads().max(1) * 4)).clamp(512, half);
            let parts: Vec<[Gf128; 3]> = (0..half)
                .into_par_iter()
                .chunks(chunk)
                .map(|is| {
                    let mut cc = [ZERO; 3];
                    for i in is {
                        let e0 = eqt[i << 1];
                        let es = e0 + eqt[(i << 1) | 1];
                        let r0 = rawt[i << 1];
                        let rs = r0 + rawt[(i << 1) | 1];
                        cc[0] += mul(mul(e0, r0), g_const);
                        cc[1] += mul(mul(e0, rs) + mul(es, r0), g_const);
                        cc[2] += mul(mul(es, rs), g_const);
                    }
                    cc
                })
                .collect();
            for p in parts {
                coeffs[0] += p[0];
                coeffs[1] += p[1];
                coeffs[2] += p[2];
            }
        } else {
            for i in 0..half {
                let e0 = eqt[i << 1];
                let es = e0 + eqt[(i << 1) | 1];
                let r0 = rawt[i << 1];
                let rs = r0 + rawt[(i << 1) | 1];
                coeffs[0] += mul(mul(e0, r0), g_const);
                coeffs[1] += mul(mul(e0, rs) + mul(es, r0), g_const);
                coeffs[2] += mul(mul(es, rs), g_const);
            }
        }
        let e = absorb(&mut *t, &coeffs);
        rounds.push(coeffs.to_vec());
        challenges.push(e);
        bind_var(&mut eqt, 0, e);
        bind_var(&mut rawt, 0, e);
    }

    // The component claim at (r_k, r_j).
    let mut pt = challenges[..a].to_vec();
    pt.extend_from_slice(&challenges[a + ell..]);
    let comp_claim = PcsPoint::new(pt, rawt[0]);
    (rounds, challenges, comp_claim)
}

// ---------------------------------------------------------------------------
// The linear Ψ-sum-check (discharge::prove_psi_claim).
// ---------------------------------------------------------------------------

use crate::discharge::PsiProof;

/// The linear Ψ-sum-check: `Σ_{k,j} Ψ(k)·eq(r_cycle,j)·Π_i comp_i(k^{(i)},j)
/// = claim` over the joint `(k | j)` layout. Returns the honest claim and
/// the proof (round messages byte-identical to the dense engine's).
pub fn prove_psi_linear(
    components: &[AddressComponent],
    r_cycle: &[Gf128],
    weights: &[Gf128],
    label: &str,
    t: &mut Transcript,
) -> (Gf128, PsiProof) {
    let d = components.len();
    let a = components[0].addr_vars * d;
    let n = components[0].cycle_vars;
    let cycles = 1usize << n;
    let q = addr_bits(components);
    let eq_c = magnetar_field::EqBits::build(r_cycle).values;
    // Ψ(k) = Σ_t w_t·k_t.
    let psi: Vec<Gf128> = (0..(1usize << a))
        .map(|k| {
            let mut acc = ZERO;
            for (tbit, &wt) in weights.iter().enumerate() {
                if (k >> tbit) & 1 == 1 {
                    acc += wt;
                }
            }
            acc
        })
        .collect();
    // The honest claim (the one-hot kill: Ψ at the addressed cell).
    let claim: Gf128 = (0..cycles).map(|u| mul(eq_c[u], psi[q[u]])).sum();
    t.absorb_field(&format!("{label}-claim"), &[claim]);
    let mut psik = psi;
    let mut raeq = vec![ONE; cycles];
    let ncoef = d + 3;
    let mut rounds: Vec<Vec<Gf128>> = Vec::with_capacity(a + n);
    let mut challenges: Vec<Gf128> = Vec::with_capacity(a + n);
    let absorb = |t: &mut Transcript, coeffs: &[Gf128], label: &str| -> Gf128 {
        let mut buf = Vec::with_capacity(coeffs.len() * 16);
        for c in coeffs {
            buf.extend_from_slice(&magnetar_hash::fe_to_bytes(*c));
        }
        t.absorb_bytes(label, &buf);
        t.challenge_field(label)
    };
    // ---- k-rounds (the per-cycle contributions chunk-reduce). ----
    let ranges = cycle_ranges(cycles);
    for bit in 0..a {
        let shift = bit + 1;
        let mut coeffs = vec![ZERO; ncoef];
        if ranges.len() > 1 {
            let parts: Vec<[Gf128; 3]> = ranges
                .par_iter()
                .map(|&(lo, hi)| {
                    let mut cc = [ZERO; 3];
                    for u in lo..hi {
                        let a_j = mul(
                            mul(eq_c[u], raeq[u]),
                            ONE + Gf128(((q[u] >> bit) & 1) as u128),
                        );
                        let b_j = mul(eq_c[u], raeq[u]);
                        let p0 = psik[(q[u] >> shift) << 1];
                        let p1 = psik[((q[u] >> shift) << 1) | 1];
                        cc[0] += mul(a_j, p0);
                        cc[1] += mul(a_j, p0 + p1) + mul(b_j, p0);
                        cc[2] += mul(b_j, p0 + p1);
                    }
                    cc
                })
                .collect();
            for p in parts {
                coeffs[0] += p[0];
                coeffs[1] += p[1];
                coeffs[2] += p[2];
            }
        } else {
            for u in 0..cycles {
                let a_j = mul(
                    mul(eq_c[u], raeq[u]),
                    ONE + Gf128(((q[u] >> bit) & 1) as u128),
                );
                let b_j = mul(eq_c[u], raeq[u]);
                let p0 = psik[(q[u] >> shift) << 1];
                let p1 = psik[((q[u] >> shift) << 1) | 1];
                coeffs[0] += mul(a_j, p0);
                coeffs[1] += mul(a_j, p0 + p1) + mul(b_j, p0);
                coeffs[2] += mul(b_j, p0 + p1);
            }
        }
        if rounds.is_empty() {
            debug_assert_eq!(
                coeffs[1..].iter().copied().sum::<Gf128>(),
                claim,
                "psi round 0 must sum to the claim"
            );
        }
        let c = absorb(&mut *t, &coeffs, label);
        rounds.push(coeffs);
        challenges.push(c);
        if ranges.len() > 1 {
            raeq.par_iter_mut().enumerate().for_each(|(u, r)| {
                *r = mul(*r, eqb(c, (q[u] >> bit) & 1 == 1));
            });
        } else {
            for u in 0..cycles {
                raeq[u] = mul(raeq[u], eqb(c, (q[u] >> bit) & 1 == 1));
            }
        }
        bind_var(&mut psik, 0, c);
    }
    // ---- j-rounds. ----
    // Per-component per-cycle weights (the slice-local products).
    let mut compw: Vec<Vec<Gf128>> = components
        .iter()
        .enumerate()
        .map(|(i, comp)| {
            let ad = comp.addr_vars;
            (0..cycles)
                .map(|u| {
                    let mut acc = ONE;
                    for b in 0..ad {
                        acc = mul(
                            acc,
                            eqb(challenges[i * ad + b], (q[u] >> (i * ad + b)) & 1 == 1),
                        );
                    }
                    acc
                })
                .collect()
        })
        .collect();
    let psi_final = psik[0];
    let mut eqt = eq_c;
    for _ in 0..n {
        let half = eqt.len() / 2;
        let mut coeffs = vec![ZERO; ncoef];
        for i in 0..half {
            let e0 = eqt[i << 1];
            let es = e0 + eqt[(i << 1) | 1];
            // Π_f (f0 + X·fs)·psi — degree d+1.
            let mut poly = vec![psi_final];
            for f in compw.iter_mut() {
                let f0 = f[i << 1];
                let fs = f0 + f[(i << 1) | 1];
                let mut next = vec![ZERO; poly.len() + 1];
                for (k, &c) in poly.iter().enumerate() {
                    next[k] += mul(c, f0);
                    next[k + 1] += mul(c, fs);
                }
                poly = next;
            }
            for (k, &c) in poly.iter().enumerate().take(ncoef) {
                coeffs[k] += mul(e0, c);
                if k + 1 < ncoef {
                    coeffs[k + 1] += mul(es, c);
                }
            }
        }
        let e = absorb(&mut *t, &coeffs, label);
        rounds.push(coeffs);
        challenges.push(e);
        bind_var(&mut eqt, 0, e);
        for f in compw.iter_mut() {
            bind_var(f, 0, e);
        }
    }
    // The per-component claims at (r_k^{(i)}, r_j).
    let component_claims: Vec<PcsPoint> = (0..d)
        .map(|i| {
            let ad = components[i].addr_vars;
            let mut pt = challenges[i * ad..(i + 1) * ad].to_vec();
            pt.extend_from_slice(&challenges[a..]);
            PcsPoint::new(pt, compw[i][0])
        })
        .collect();
    for c in &component_claims {
        t.absorb_field(&format!("{label}-comp"), &[c.value]);
    }
    (
        claim,
        PsiProof {
            rounds,
            component_claims,
        },
    )
}

// ---------------------------------------------------------------------------
// The linear selector check (discharge::prove_selector_shout).
// ---------------------------------------------------------------------------

use crate::discharge::{SelectorCheckSpec, SelectorShoutSpec};

/// One selector factor's linear run: the round messages and the component
/// claims (the same shape the dense prover emits).
pub struct SelectorLinearRun {
    pub rounds: Vec<Vec<Gf128>>,
    pub component_claims: Vec<PcsPoint>,
}

/// The linear selector sum-check: `Σ_{k,h,j} Πcomps(k,j)·eq(r_j,j)·
/// eq(r_h,h)·sel(h,k) = claim` over the joint `(k | h | j)` layout.
/// `d = 1` (the fetch component).
pub fn prove_selector_linear(
    spec: &SelectorShoutSpec,
    f: &SelectorCheckSpec,
    comp: &AddressComponent,
    label: &str,
    t: &mut Transcript,
) -> SelectorLinearRun {
    let (a, n) = (spec.a, spec.n);
    let hv = f.h_vars;
    let cycles = 1usize << n;
    let q = addr_bits(std::slice::from_ref(comp));
    let eq_c = magnetar_field::EqBits::build(&spec.r_j).values;
    // SELH(k) = Σ_h eq(r_h, h)·sel(h, k) — folded at the challenges.
    let eq_h = magnetar_field::EqBits::build(&f.r_h).values;
    let mut selh: Vec<Gf128> = (0..(1usize << a))
        .map(|k| {
            let mut acc = ZERO;
            for h in 0..(1usize << hv) {
                acc += mul(eq_h[h], f.rom_sel[h | (k << hv)]);
            }
            acc
        })
        .collect();
    let mut raeq = vec![ONE; cycles];
    let jv = a + hv + n;
    let mut rounds: Vec<Vec<Gf128>> = Vec::with_capacity(jv);
    let mut challenges: Vec<Gf128> = Vec::with_capacity(jv);
    let absorb = |t: &mut Transcript, coeffs: &[Gf128; 5], label: &str| -> Gf128 {
        let mut buf = Vec::with_capacity(coeffs.len() * 16);
        for c in coeffs {
            buf.extend_from_slice(&magnetar_hash::fe_to_bytes(*c));
        }
        t.absorb_bytes(label, &buf);
        t.challenge_field(label)
    };
    // ---- k-rounds. ----
    for bit in 0..a {
        let shift = bit + 1;
        let mut coeffs = [ZERO; 5];
        for u in 0..cycles {
            let a_j = mul(
                mul(eq_c[u], raeq[u]),
                ONE + Gf128(((q[u] >> bit) & 1) as u128),
            );
            let b_j = mul(eq_c[u], raeq[u]);
            let s0 = selh[(q[u] >> shift) << 1];
            let s1 = selh[((q[u] >> shift) << 1) | 1];
            coeffs[0] += mul(a_j, s0);
            coeffs[1] += mul(a_j, s0 + s1) + mul(b_j, s0);
            coeffs[2] += mul(b_j, s0 + s1);
        }
        if rounds.is_empty() {
            debug_assert_eq!(
                coeffs[1] + coeffs[2] + coeffs[3] + coeffs[4],
                f.claim,
                "selector round 0 must sum to the claim"
            );
        }
        let c = absorb(&mut *t, &coeffs, label);
        rounds.push(coeffs.to_vec());
        challenges.push(c);
        for u in 0..cycles {
            raeq[u] = mul(raeq[u], eqb(c, (q[u] >> bit) & 1 == 1));
        }
        bind_var(&mut selh, 0, c);
    }
    // ---- h-rounds. ----
    let raw = raeq.clone();
    let sj: Gf128 = eq_c.iter().zip(raw.iter()).map(|(&e, &r)| mul(e, r)).sum();
    // selr(h) = sel-MLE(h, r_k): fold the sel table's k-dim (high bits).
    let mut selr = f.rom_sel.clone();
    for &c in &challenges[..a] {
        bind_var(&mut selr, hv, c);
    }
    debug_assert_eq!(selr.len(), 1usize << hv);
    let mut eqhv = ONE;
    for b in 0..hv {
        let eq_rest = magnetar_field::EqBits::build(&f.r_h[b + 1..]).values;
        let mut s0 = ZERO;
        let mut s1 = ZERO;
        for (i, &e) in eq_rest.iter().enumerate() {
            s0 += mul(e, selr[i << 1]);
            s1 += mul(e, selr[(i << 1) | 1]);
        }
        let a_const = ONE + f.r_h[b];
        // (A + X)·(S0 + X·(S0+S1)) — expanded directly.
        let d0 = mul(sj, s0);
        let d1 = mul(sj, s0 + s1);
        let coeffs = [
            mul(eqhv, mul(a_const, d0)),
            mul(eqhv, d0 + mul(a_const, d1)),
            mul(eqhv, d1),
            ZERO,
            ZERO,
        ];
        let d = absorb(&mut *t, &coeffs, label);
        rounds.push(coeffs.to_vec());
        challenges.push(d);
        eqhv = mul(eqhv, ONE + f.r_h[b] + d);
        bind_var(&mut selr, 0, d);
    }
    // ---- j-rounds. ----
    let const_h = mul(eqhv, selr[0]);
    let mut eqt = eq_c;
    let mut rawt = raw;
    for _ in 0..n {
        let half = eqt.len() / 2;
        let mut coeffs = [ZERO; 5];
        for i in 0..half {
            let e0 = eqt[i << 1];
            let es = e0 + eqt[(i << 1) | 1];
            let r0 = rawt[i << 1];
            let rs = r0 + rawt[(i << 1) | 1];
            coeffs[0] += mul(mul(e0, r0), const_h);
            coeffs[1] += mul(mul(e0, rs) + mul(es, r0), const_h);
            coeffs[2] += mul(mul(es, rs), const_h);
        }
        let e = absorb(&mut *t, &coeffs, label);
        rounds.push(coeffs.to_vec());
        challenges.push(e);
        bind_var(&mut eqt, 0, e);
        bind_var(&mut rawt, 0, e);
    }
    let mut pt = challenges[..a].to_vec();
    pt.extend_from_slice(&challenges[a + hv..]);
    SelectorLinearRun {
        rounds,
        component_claims: vec![PcsPoint::new(pt, rawt[0])],
    }
}

// ---------------------------------------------------------------------------
// The linear cross-step transition argument (cross_step::prove_cross_step's
// S1 sum-check).
// ---------------------------------------------------------------------------

use crate::cross_step::CrossStepSpec;

// ---------------------------------------------------------------------------
// The linear batched mirror one-hotness sum-check (shout::prove_onehot's
// core) — Hotwire (ePrint 2026/3226) §4, Lemmas 4.1–4.2.
// ---------------------------------------------------------------------------

use crate::{mirror_pi, OneHotProof};

/// The linear batched mirror one-hotness sum-check: prove, for `Q`
/// components sharing the cycle cube,
/// `Σ_j eq(ρ, j)·Σ_q α_q·R_q(j)·R̄_q(j) = Σ_q α_q·π_{w_q}(r_q)`
/// over the cycle cube, binding the cycle variables in increasing order
/// — where `R_q(j) = Â_q(r_q, j)` and `R̄_q(j) = Â_q(r̄_q, j)` are the
/// sparse per-cycle address rows at the component's mirror points.
///
/// The summand per component is a product of three multilinear factors
/// (eq × R × R̄). Instead of the dense engine's per-position outer
/// product, the rounds run on **weight-hoisted pair arithmetic**:
///
/// * the eq factor splits per round as `(1+ρ_b) + X` over the round
///   variable and `w_i = eq(ρ_{b+1..}, i)` over the still-Boolean
///   positions — only the suffix eq table multiplies the per-position
///   products (3 weighted products per component);
/// * the per-component pair product `(a0 + X·s)(b0 + X·t)` needs only its
///   three X-coefficients: `a0·b0`, `a0·b1 + a1·b0`, and `s·t` — **4
///   CLMULs + 3 weighted CLMULs per (position, component)**, against the
///   Δ* pair-cube's ~12 (two squarings, four products, four weighted
///   products, and the `C·R'` term's two more);
/// * the bound coordinates fold into the running constant
///   `eqv = Π_{i<b} eq(ρ_i, c_i)`; the still-Boolean eq table is rebuilt
///   per round (`O(2^{n-b})`, one tensor build — never a per-round eq
///   materialization of the full cube), and it is **shared across all Q
///   components**, which is the batching dividend: one fold pass, one
///   suffix table, one transcript round per round instead of Q.
///
/// Round messages are byte-identical to the dense engine's (cross-validated
/// by `onehot_linear_matches_dense`); the verifier is unchanged.
#[allow(clippy::too_many_arguments)]
pub fn prove_onehot_batched_linear(
    rows: &[&[Gf128]],
    rows_bar: &[&[Gf128]],
    rho: &[Gf128],
    r_points: &[Vec<Gf128>],
    alphas: &[Gf128],
    label: &str,
    t: &mut Transcript,
) -> (OneHotProof, Vec<Gf128>) {
    let q = rows.len();
    let n = rho.len();
    debug_assert_eq!(rows_bar.len(), q);
    debug_assert_eq!(r_points.len(), q);
    debug_assert_eq!(alphas.len(), q);
    debug_assert!(q >= 1);
    for qq in 0..q {
        debug_assert_eq!(rows[qq].len(), 1usize << n);
        debug_assert_eq!(rows_bar[qq].len(), 1usize << n);
    }
    // The nonzero claim: Σ_q α_q·π_wq(r_q) — an all-zero component drives
    // its R_q·R̄_q to 0 and so must fail against this constant.
    let mut claim = ZERO;
    for (qq, &a) in alphas.iter().enumerate() {
        claim += mul(a, mirror_pi(&r_points[qq]));
    }
    // Working copies of the row tables (bound round by round).
    let mut tabs: Vec<Vec<Gf128>> = Vec::with_capacity(2 * q);
    let mut tabs_bar: Vec<Vec<Gf128>> = Vec::with_capacity(q);
    for qq in 0..q {
        tabs.push(rows[qq].to_vec());
        tabs_bar.push(rows_bar[qq].to_vec());
    }
    let mut rounds: Vec<Vec<Gf128>> = Vec::with_capacity(n);
    let mut challenges: Vec<Gf128> = Vec::with_capacity(n);
    let mut eqv = ONE;
    let absorb = |t: &mut Transcript, coeffs: &[Gf128; 4]| -> Gf128 {
        let mut buf = Vec::with_capacity(4 * 16);
        for c in coeffs {
            buf.extend_from_slice(&magnetar_hash::fe_to_bytes(*c));
        }
        t.absorb_bytes(label, &buf);
        t.challenge_field(label)
    };
    for b in 0..n {
        let half = 1usize << (n - 1 - b);
        // The suffix eq table over the still-Boolean bits b+1..n-1 —
        // shared by every component (the batching dividend).
        let w = magnetar_field::EqBits::build(&rho[b + 1..]).values;
        debug_assert_eq!(w.len(), half);
        let a_const = ONE + rho[b];
        // Per component: S_k(q) = Σ_i w_i · pair-product coefficient k
        // — the i-loop chunk-reduces (XOR accumulators, order-free).
        let par_round = half >= CYCLE_PAR_THRESHOLD;
        let s_parts: Vec<Vec<Vec<Gf128>>> = if par_round {
            let chunk = (half / (rayon::current_num_threads().max(1) * 4)).clamp(512, half);
            (0..half)
                .into_par_iter()
                .chunks(chunk)
                .map(|is| {
                    let mut s0 = vec![ZERO; q];
                    let mut s1 = vec![ZERO; q];
                    let mut s2 = vec![ZERO; q];
                    for i in is {
                        let wi = w[i];
                        for qq in 0..q {
                            let a0 = tabs[qq][i << 1];
                            let a1 = tabs[qq][(i << 1) | 1];
                            let b0 = tabs_bar[qq][i << 1];
                            let b1 = tabs_bar[qq][(i << 1) | 1];
                            let p = mul(a0, b0);
                            let c1 = mul(a0, b1);
                            let c2 = mul(a1, b0);
                            let u = c1 + c2;
                            let st = mul(a0 + a1, b0 + b1);
                            s0[qq] += mul(wi, p);
                            s1[qq] += mul(wi, u);
                            s2[qq] += mul(wi, st);
                        }
                    }
                    vec![s0, s1, s2]
                })
                .collect()
        } else {
            Vec::new()
        };
        let (s0, s1, s2): (Vec<Gf128>, Vec<Gf128>, Vec<Gf128>) = if par_round {
            let mut s0 = vec![ZERO; q];
            let mut s1 = vec![ZERO; q];
            let mut s2 = vec![ZERO; q];
            for part in &s_parts {
                for qq in 0..q {
                    s0[qq] += part[0][qq];
                    s1[qq] += part[1][qq];
                    s2[qq] += part[2][qq];
                }
            }
            (s0, s1, s2)
        } else {
            let mut s0 = vec![ZERO; q];
            let mut s1 = vec![ZERO; q];
            let mut s2 = vec![ZERO; q];
            for i in 0..half {
                let wi = w[i];
                for qq in 0..q {
                    // Increasing order: the round binds the table's variable
                    // 0 — the pair is (t[2i], t[2i+1]), position i = bits
                    // b+1..n-1.
                    let a0 = tabs[qq][i << 1];
                    let a1 = tabs[qq][(i << 1) | 1];
                    let b0 = tabs_bar[qq][i << 1];
                    let b1 = tabs_bar[qq][(i << 1) | 1];
                    // The pair product's three X-coefficients: 4 CLMULs.
                    let p = mul(a0, b0); // a0·b0
                    let c1 = mul(a0, b1);
                    let c2 = mul(a1, b0);
                    let u = c1 + c2; // a0·b1 + a1·b0
                    let st = mul(a0 + a1, b0 + b1); // s·t
                                                    // 3 weighted CLMULs.
                    s0[qq] += mul(wi, p);
                    s1[qq] += mul(wi, u);
                    s2[qq] += mul(wi, st);
                }
            }
            (s0, s1, s2)
        };
        // T_k = Σ_q α_q·S_k(q), then m(X) = eqv·((1+ρ_b) + X)·(T0 + X·T1 + X²·T2).
        let mut t0 = ZERO;
        let mut t1 = ZERO;
        let mut t2 = ZERO;
        for qq in 0..q {
            let a = alphas[qq];
            t0 += mul(a, s0[qq]);
            t1 += mul(a, s1[qq]);
            t2 += mul(a, s2[qq]);
        }
        let c = eqv;
        let coeffs = [
            mul(c, mul(a_const, t0)),
            mul(c, mul(a_const, t1) + t0),
            mul(c, mul(a_const, t2) + t1),
            mul(c, t2),
        ];
        if rounds.is_empty() {
            // m(0)+m(1)+m(2)+m(3) = the claim: ρ_0·(T0+T1+T2) in char 2.
            debug_assert_eq!(
                coeffs[0] + coeffs[1] + coeffs[2] + coeffs[3],
                claim,
                "onehot round 0 must sum to the claim"
            );
        }
        let ch = absorb(&mut *t, &coeffs);
        rounds.push(coeffs.to_vec());
        challenges.push(ch);
        eqv = mul(eqv, ONE + rho[b] + ch);
        for qq in 0..q {
            bind_var(&mut tabs[qq], 0, ch);
            bind_var(&mut tabs_bar[qq], 0, ch);
        }
    }
    (
        OneHotProof {
            r: r_points.to_vec(),
            rounds,
            v_at_r: tabs.iter().map(|t| t[0]).collect(),
            v_at_rbar: tabs_bar.iter().map(|t| t[0]).collect(),
        },
        challenges,
    )
}

/// The linear S1 sum-check: `Σ_{k,k',t,h,j} A(k,j)·ASH(k',j)·L_t(t,j)·
/// L_h(h,j)·eq(r_j,j)·(α₀ + γ·TT(k,k',t,h)) = α₀ + γ` over the joint
/// `(k | k' | t | h | j)` layout, bound in increasing order. Round messages
/// byte-identical to the sparse prover's; every round is `O(T)` via the
/// one-hot kills (A over `k`, ASH over `k'`) and the tiny folded TT table.
///
/// Returns `(rounds, challenges, [a_claim, ash_claim, lt_claim, lh_claim])`.
#[allow(clippy::too_many_arguments)]
pub fn prove_cross_step_s1_linear(
    spec: &CrossStepSpec,
    fetch: &AddressComponent,
    taken: &[Gf128],
    halt: &[Gf128],
    alpha0: Gf128,
    gamma: Gf128,
    r_j: &[Gf128],
    label: &str,
    t: &mut Transcript,
) -> (Vec<Vec<Gf128>>, Vec<Gf128>, [Gf128; 4]) {
    let a = spec.a;
    let n = spec.n;
    let cycles = 1usize << n;
    let q = addr_bits(std::slice::from_ref(fetch));
    // The shifted address trace (ASH's one-hot per cycle).
    let nq: Vec<usize> = (0..cycles)
        .map(|j| {
            if j + 1 < cycles {
                q[j + 1]
            } else {
                match spec.next_pc_public {
                    Some(pc) => pc,
                    None => q[j],
                }
            }
        })
        .collect();
    let eq_c = magnetar_field::EqBits::build(r_j).values;
    let mut tt = spec.tt.clone();
    let mut raeq = vec![ONE; cycles];
    let mut asheq = vec![ONE; cycles];
    let jv = 2 * a + 2 + n;
    let ncoef = 7; // 4 dense + 2 public (the engine's degree cap)
    let mut rounds: Vec<Vec<Gf128>> = Vec::with_capacity(jv);
    let mut challenges: Vec<Gf128> = Vec::with_capacity(jv);
    let absorb = |t: &mut Transcript, coeffs: &[Gf128], label: &str| -> Gf128 {
        let mut buf = Vec::with_capacity(coeffs.len() * 16);
        for c in coeffs {
            buf.extend_from_slice(&magnetar_hash::fe_to_bytes(*c));
        }
        t.absorb_bytes(label, &buf);
        t.challenge_field(label)
    };
    // The (t, h)-summed TT value with the link weights, at an explicit
    // low-part index and bit layout: `idx = low | (t << t_off) |
    // (h << (t_off + 1))`.
    let tt_sum = |tt: &[Gf128], low: usize, t_off: usize, j: usize| -> Gf128 {
        let mut acc = ZERO;
        for h in 0..2usize {
            for tb in 0..2usize {
                let lt = ONE + Gf128(tb as u128) + taken[j];
                let lh = ONE + Gf128(h as u128) + halt[j];
                acc += mul(mul(lt, lh), tt[low | (tb << t_off) | (h << (t_off + 1))]);
            }
        }
        acc
    };

    // ---- k-rounds (the A kill; the k'-sum kills ASH inline). ----
    for bit in 0..a {
        let krem_bits = a - bit; // TT's remaining k width (incl. round bit)
        let mut coeffs = vec![ZERO; ncoef];
        for u in 0..cycles {
            let a_j = mul(
                mul(eq_c[u], raeq[u]),
                ONE + Gf128(((q[u] >> bit) & 1) as u128),
            );
            let b_j = mul(eq_c[u], raeq[u]);
            let base = ((q[u] >> (bit + 1)) << 1) | (nq[u] << krem_bits);
            let t_off = krem_bits + a;
            let t0 = tt_sum(&tt, base, t_off, u);
            let t1 = tt_sum(&tt, base | 1, t_off, u);
            coeffs[0] += mul(a_j, alpha0 + mul(gamma, t0));
            coeffs[1] += mul(a_j, mul(gamma, t0 + t1)) + mul(b_j, alpha0 + mul(gamma, t0));
            coeffs[2] += mul(b_j, mul(gamma, t0 + t1));
        }
        // NOTE: no honest-data identity assert here — the prover must
        // also run on adversarial witnesses (the tamper tests prove
        // bad paths through this code), and the round-sum identity is
        // the *verifier's* check (release: the jumped-pc sub-proof trips
        // a data-dependent debug_assert here; the honest-path identity
        // is covered by cross_step_roundtrip's verify).
        let c = absorb(&mut *t, &coeffs, label);
        rounds.push(coeffs);
        challenges.push(c);
        for u in 0..cycles {
            raeq[u] = mul(raeq[u], eqb(c, (q[u] >> bit) & 1 == 1));
        }
        bind_var(&mut tt, 0, c);
    }
    let a_row = raeq; // A-MLE(r_k, j)
                      // ---- k'-rounds (the ASH kill). ----
    for bit in 0..a {
        let krem_bits = a - bit;
        let mut coeffs = vec![ZERO; ncoef];
        for u in 0..cycles {
            let a_j = mul(
                mul(mul(eq_c[u], a_row[u]), asheq[u]),
                ONE + Gf128(((nq[u] >> bit) & 1) as u128),
            );
            let b_j = mul(mul(eq_c[u], a_row[u]), asheq[u]);
            let base = (nq[u] >> (bit + 1)) << 1;
            let t0 = tt_sum(&tt, base, krem_bits, u);
            let t1 = tt_sum(&tt, base | 1, krem_bits, u);
            coeffs[0] += mul(a_j, alpha0 + mul(gamma, t0));
            coeffs[1] += mul(a_j, mul(gamma, t0 + t1)) + mul(b_j, alpha0 + mul(gamma, t0));
            coeffs[2] += mul(b_j, mul(gamma, t0 + t1));
        }
        let c = absorb(&mut *t, &coeffs, label);
        rounds.push(coeffs);
        challenges.push(c);
        for u in 0..cycles {
            asheq[u] = mul(asheq[u], eqb(c, (nq[u] >> bit) & 1 == 1));
        }
        bind_var(&mut tt, 0, c);
    }
    let ash_row = asheq; // ASH-MLE(r_k', j)
                         // ---- the t-round. ----
    let lt_row;
    {
        // Only h is summed here (t is the round variable): the TT slice
        // at t = β weighted by L_h.
        let hsum = |tt: &[Gf128], low: usize, j: usize| -> Gf128 {
            let mut acc = ZERO;
            for h in 0..2usize {
                let lh = ONE + Gf128(h as u128) + halt[j];
                acc += mul(lh, tt[low | (h << 1)]);
            }
            acc
        };
        let mut coeffs = vec![ZERO; ncoef];
        for u in 0..cycles {
            // L_t's MLE in t: (1 + taken) + X.
            let a_j = mul(mul(mul(eq_c[u], a_row[u]), ash_row[u]), ONE + taken[u]);
            let b_j = mul(mul(mul(eq_c[u], a_row[u]), ash_row[u]), ONE);
            let t0 = hsum(&tt, 0, u);
            let t1 = hsum(&tt, 1, u);
            coeffs[0] += mul(a_j, alpha0 + mul(gamma, t0));
            coeffs[1] += mul(a_j, mul(gamma, t0 + t1)) + mul(b_j, alpha0 + mul(gamma, t0));
            coeffs[2] += mul(b_j, mul(gamma, t0 + t1));
        }
        let c = absorb(&mut *t, &coeffs, label);
        rounds.push(coeffs);
        challenges.push(c);
        bind_var(&mut tt, 0, c);
        lt_row = (0..cycles).map(|u| ONE + c + taken[u]).collect::<Vec<_>>();
    }
    // ---- the h-round. ----
    let lh_row;
    {
        let mut coeffs = vec![ZERO; ncoef];
        for u in 0..cycles {
            let w = mul(mul(mul(eq_c[u], a_row[u]), ash_row[u]), lt_row[u]);
            // L_h's MLE in h: (1 + halt) + X.
            let a_j = mul(w, ONE + halt[u]);
            let b_j = w;
            let t0 = tt[0];
            let t1 = tt[1];
            coeffs[0] += mul(a_j, alpha0 + mul(gamma, t0));
            coeffs[1] += mul(a_j, mul(gamma, t0 + t1)) + mul(b_j, alpha0 + mul(gamma, t0));
            coeffs[2] += mul(b_j, mul(gamma, t0 + t1));
        }
        let c = absorb(&mut *t, &coeffs, label);
        rounds.push(coeffs);
        challenges.push(c);
        bind_var(&mut tt, 0, c);
        lh_row = (0..cycles).map(|u| ONE + c + halt[u]).collect::<Vec<_>>();
    }
    let ttval = tt[0];
    // ---- j-rounds: eq_c × the four per-cycle factor vectors × const. ----
    let const_h = alpha0 + mul(gamma, ttval);
    let mut eqt = eq_c;
    let mut aw = a_row;
    let mut sw = ash_row;
    let mut ltw = lt_row;
    let mut lhw = lh_row;
    for _ in 0..n {
        let half = eqt.len() / 2;
        let mut coeffs = vec![ZERO; ncoef];
        for i in 0..half {
            let e0 = eqt[i << 1];
            let es = e0 + eqt[(i << 1) | 1];
            // Π (f0 + X·fs) over the four factor vectors.
            let mut poly = [ONE, ZERO, ZERO, ZERO, ZERO];
            for f in [&aw, &sw, &ltw, &lhw] {
                let f0 = f[i << 1];
                let fs = f0 + f[(i << 1) | 1];
                let mut next = [ZERO; 5];
                for (e, &pv) in poly.iter().enumerate() {
                    if pv == ZERO {
                        continue;
                    }
                    next[e] += mul(pv, f0);
                    next[e + 1] += mul(pv, fs);
                }
                poly = next;
            }
            coeffs[0] += mul(mul(e0, poly[0]), const_h);
            coeffs[1] += mul(mul(e0, poly[1]) + mul(es, poly[0]), const_h);
            coeffs[2] += mul(mul(e0, poly[2]) + mul(es, poly[1]), const_h);
            coeffs[3] += mul(mul(e0, poly[3]) + mul(es, poly[2]), const_h);
            coeffs[4] += mul(mul(e0, poly[4]) + mul(es, poly[3]), const_h);
            coeffs[5] += mul(mul(es, poly[4]), const_h);
        }
        let e = absorb(&mut *t, &coeffs, label);
        rounds.push(coeffs);
        challenges.push(e);
        bind_var(&mut eqt, 0, e);
        bind_var(&mut aw, 0, e);
        bind_var(&mut sw, 0, e);
        bind_var(&mut ltw, 0, e);
        bind_var(&mut lhw, 0, e);
    }
    (rounds, challenges, [aw[0], sw[0], ltw[0], lhw[0]])
}

// The sum-to-one (st1) argument is GONE: the mirror one-hot check
// (Hotwire Lemma 4.1) rejects the all-zero component directly — the
// nonzero claim Σ_q α_q·π_wq(r_q) makes the identity inhomogeneous.

#[cfg(test)]
mod cum_tests {
    use super::*;

    /// The chunked CUM scan must reproduce the sequential scan exactly at
    /// both inclusive settings (the debug harness for the j-rounds' CUM).
    #[test]
    fn chunked_cum_matches_sequential() {
        use rand::RngExt;
        let mut rng = rand::rng();
        let cycles = 1usize << 12;
        let wfaeq: Vec<Gf128> = (0..cycles).map(|_| Gf128(rng.random::<u128>())).collect();
        let inc_final: Vec<Gf128> = (0..cycles).map(|_| Gf128(rng.random::<u128>())).collect();
        let m0s = Gf128(rng.random::<u128>());
        let k_ranges = cycle_ranges(cycles);
        assert!(k_ranges.len() > 1, "the parallel path must fire");
        for &inclusive in &[false, true] {
            // Sequential reference.
            let mut cum_ref = vec![ZERO; cycles];
            let mut run = ZERO;
            for u in 0..cycles {
                let wiv = mul(wfaeq[u], inc_final[u]);
                if inclusive {
                    run += wiv;
                }
                cum_ref[u] = m0s + run;
                if !inclusive {
                    run += wiv;
                }
            }
            // The chunked path (mirrors prove_port_linear's).
            let locals: Vec<Vec<Gf128>> = k_ranges
                .par_iter()
                .map(|&(lo, hi)| {
                    let mut l = vec![ZERO; hi - lo];
                    let mut run = ZERO;
                    for (i, u) in (lo..hi).enumerate() {
                        let wiv = mul(wfaeq[u], inc_final[u]);
                        if inclusive {
                            run += wiv;
                        }
                        l[i] = run;
                        if !inclusive {
                            run += wiv;
                        }
                    }
                    l
                })
                .collect();
            let mut cum = vec![ZERO; cycles];
            let mut base = ZERO;
            for (c, &(lo, hi)) in k_ranges.iter().enumerate() {
                let b = base + m0s;
                for (i, v) in cum[lo..hi].iter_mut().enumerate() {
                    *v = b + locals[c][i];
                }
                let last = locals[c][hi - lo - 1];
                if !inclusive {
                    base += last + mul(wfaeq[hi - 1], inc_final[hi - 1]);
                } else {
                    base += last;
                }
            }
            assert_eq!(cum, cum_ref, "inclusive={inclusive}");
        }
    }
}

#[cfg(test)]
mod onehot_tests {
    use super::*;

    fn rg(rng: &mut impl rand::Rng) -> Gf128 {
        Gf128(rand::RngExt::random::<u128>(rng))
    }

    /// A random one-hot component (exactly one set bit per cycle).
    fn random_one_hot(ad: usize, n: usize, rng: &mut impl rand::Rng) -> crate::AddressComponent {
        use rand::RngExt;
        let cycles = 1usize << n;
        let mut b = vec![false; (1usize << ad) * cycles];
        for j in 0..cycles {
            b[rng.random_range(0..(1usize << ad)) + j * (1usize << ad)] = true;
        }
        crate::AddressComponent::from_bits(ad, n, &b)
    }

    /// The linear batched mirror prover emits **byte-identical** round
    /// messages, challenges, and terminal claims to the generic dense
    /// engine's for the same statement, for every batch size `Q` — the
    /// cross-validation that gates its use in the protocol (the verifier
    /// is unchanged).
    #[test]
    fn onehot_linear_matches_dense() {
        use magnetar_sumcheck::public::EqFactor;
        use rand::RngExt;
        let mut rng = rand::rng();
        for &(ad, n, q) in &[(3usize, 5usize, 1usize), (5, 6, 2), (8, 4, 3), (4, 1, 2)] {
            let comps: Vec<crate::AddressComponent> =
                (0..q).map(|_| random_one_hot(ad, n, &mut rng)).collect();
            let addrs: Vec<Vec<usize>> = comps
                .iter()
                .map(|c| addr_bits(std::slice::from_ref(c)))
                .collect();
            // The shared transcript schedule: per-component mirror points,
            // then batching coefficients, then ρ.
            let (r_points, alphas, rho) = {
                let mut t = magnetar_hash::Transcript::new("oh", &[b"test"]);
                let (rp, al) = crate::sample_mirror_points(&mut t, &vec![ad; q], "oh");
                let rho = t.challenge_field_vec("oh-rho", n);
                (rp, al, rho)
            };
            // The row tables at each component's own mirror point.
            let rows: Vec<Vec<Gf128>> = comps
                .iter()
                .zip(addrs.iter())
                .zip(r_points.iter())
                .map(|((c, a), r)| c.row_at_sparse(r, a))
                .collect();
            let rows_bar: Vec<Vec<Gf128>> = comps
                .iter()
                .zip(addrs.iter())
                .zip(r_points.iter())
                .map(|((c, a), r)| c.row_at_sparse(&crate::mirror_point(r), a))
                .collect();
            // The claim: Σ_q α_q·π_w(r_q).
            let claim: Gf128 = alphas
                .iter()
                .zip(r_points.iter())
                .map(|(&a, r)| mul(a, crate::mirror_pi(r)))
                .fold(ZERO, |x, y| x + y);
            // ---- the generic dense engine (the reference path). ----
            let (e_rounds, e_pt, e_claims) = {
                let spec = magnetar_sumcheck::SumcheckSpec {
                    num_vars: n,
                    dense: {
                        let mut d = Vec::new();
                        for qq in 0..q {
                            d.push(rows[qq].clone());
                            d.push(rows_bar[qq].clone());
                        }
                        d
                    },
                    public: vec![Box::new(EqFactor::new(rho.clone()))],
                    terms: (0..q)
                        .map(|qq| magnetar_sumcheck::Term {
                            coeff: alphas[qq],
                            dense: vec![2 * qq, 2 * qq + 1],
                            public: vec![0],
                        })
                        .collect(),
                    claim,
                };
                let mut pr = magnetar_sumcheck::engine::SumcheckProver::new(
                    &spec,
                    magnetar_sumcheck::BindOrder::Increasing,
                );
                let mut rounds = Vec::new();
                let mut t = magnetar_hash::Transcript::new("oh", &[b"test"]);
                crate::sample_mirror_points(&mut t, &vec![ad; q], "oh"); // consume identically
                t.challenge_field_vec("oh-rho", n);
                for _ in 0..n {
                    let msg = pr.message();
                    rounds.push(msg.0.clone());
                    pr.absorb_and_fold(&mut t, "oh");
                }
                let pt = pr.challenges();
                let (claims, _) = pr.finish();
                (rounds, pt, claims)
            };
            // ---- the linear prover (same transcript schedule). ----
            let mut t = magnetar_hash::Transcript::new("oh", &[b"test"]);
            crate::sample_mirror_points(&mut t, &vec![ad; q], "oh");
            t.challenge_field_vec("oh-rho", n);
            let rows_ref: Vec<&[Gf128]> = rows.iter().map(|v| v.as_slice()).collect();
            let bars_ref: Vec<&[Gf128]> = rows_bar.iter().map(|v| v.as_slice()).collect();
            let (proof, pt) = prove_onehot_batched_linear(
                &rows_ref, &bars_ref, &rho, &r_points, &alphas, "oh", &mut t,
            );
            assert_eq!(
                proof.rounds.len(),
                e_rounds.len(),
                "round count (ad={ad}, n={n}, q={q})"
            );
            for (m, e) in proof.rounds.iter().zip(e_rounds.iter()) {
                assert_eq!(m, e, "round message (ad={ad}, n={n}, q={q})");
                assert_eq!(m.len(), 4, "degree-3 shape: 4 coefficients");
            }
            assert_eq!(pt, e_pt, "challenge point (ad={ad}, n={n}, q={q})");
            for qq in 0..q {
                assert_eq!(
                    proof.v_at_r[qq],
                    e_claims[2 * qq],
                    "v_at_r (ad={ad}, n={n}, q={q})"
                );
                assert_eq!(
                    proof.v_at_rbar[qq],
                    e_claims[2 * qq + 1],
                    "v_at_rbar (ad={ad}, n={n}, q={q})"
                );
            }
        }
    }

    /// The mirror identity itself (Hotwire Lemma 4.1): a one-hot slice
    /// satisfies `ẽ(r)·ẽ(r̄) = π_w(r)` at every point, and every non-one-hot
    /// slice — all-zero, a collision, a non-bit entry — violates it at a
    /// random point with the Lemma's `2w/|F|` bound. This is the
    /// mathematical core that lets the check replace both the Δ* collision
    /// check and the sum-to-one argument.
    #[test]
    fn mirror_identity_characterizes_one_hot() {
        use magnetar_field::eval_mle;
        let mut rng = rand::rng();
        for w in [1usize, 2, 3, 5, 8] {
            let n = 1usize << w;
            let r: Vec<Gf128> = (0..w).map(|_| rg(&mut rng)).collect();
            let rbar = crate::mirror_point(&r);
            let pi = crate::mirror_pi(&r);
            // (a) every one-hot vector passes at every point.
            for y in 0..n {
                let mut e = vec![ZERO; n];
                e[y] = ONE;
                let vr = eval_mle(&e, &r);
                let vb = eval_mle(&e, &rbar);
                assert_eq!(mul(vr, vb), pi, "one-hot y={y} w={w}");
            }
            // (b) the all-zero vector fails (this is what the Δ*-based
            // check could not see, and what forced the st1 argument).
            let z = vec![ZERO; n];
            assert_eq!(mul(eval_mle(&z, &r), eval_mle(&z, &rbar)), ZERO);
            assert_ne!(ZERO, pi, "π_w(r) nonzero for random r");
            // (c) collisions (two ones) fail at a random point.
            for _ in 0..20 {
                let (mut y1, mut y2);
                use rand::RngExt;
                loop {
                    y1 = rng.random_range(0..n);
                    y2 = rng.random_range(0..n);
                    if y1 != y2 {
                        break;
                    }
                }
                let mut e = vec![ZERO; n];
                e[y1] = ONE;
                e[y2] = ONE;
                let vr = eval_mle(&e, &r);
                let vb = eval_mle(&e, &rbar);
                assert_ne!(mul(vr, vb), pi, "collision w={w}");
            }
            // (d) non-bit entries fail (the identity pins every entry).
            for _ in 0..20 {
                let y = {
                    use rand::RngExt;
                    rng.random_range(0..n)
                };
                let mut e = vec![ZERO; n];
                e[y] = ONE;
                e[y] += rg(&mut rng); // a random field element, not a bit
                let vr = eval_mle(&e, &r);
                let vb = eval_mle(&e, &rbar);
                assert_ne!(mul(vr, vb), pi, "non-bit entry w={w}");
            }
        }
    }

    /// The batched soundness shape: a batch containing one bad component
    /// fails the batched identity at the sampled challenges — the `α_q`
    /// separation prevents cross-component cancellation, and the random
    /// `ρ` mixes the cycles (Lemma 4.2). We probe the honest-prover claim
    /// directly: the true sum of the batched summand with the bad
    /// component differs from `Σ_q α_q·π_q` for random challenges.
    #[test]
    fn mirror_batch_rejects_bad_components() {
        use rand::RngExt;
        let mut rng = rand::rng();
        let (ad, n, q) = (3usize, 4usize, 3usize);
        let comps: Vec<crate::AddressComponent> =
            (0..q).map(|_| random_one_hot(ad, n, &mut rng)).collect();
        // Corrupt one component's slice at one cycle: a collision.
        let bad_bits = {
            let mut b = vec![false; (1usize << ad) * (1usize << n)];
            let (j0, y1, y2) = (2usize, 1usize, 4usize);
            b[y1 + j0 * (1usize << ad)] = true;
            b[y2 + j0 * (1usize << ad)] = true;
            b
        };
        let mut bad = comps.clone();
        bad[1] = crate::AddressComponent::from_bits(ad, n, &bad_bits);
        // The bad component's per-cycle slice at j0 is not one-hot: the
        // mirror product at its extracted row is NOT the reference check
        // (the honest identity would need it over the true slice).
        let mut failures = 0;
        for _ in 0..16 {
            let (r_points, alphas, rho) = {
                let mut t = magnetar_hash::Transcript::new("oh", &[b"test"]);
                let (rp, al) = crate::sample_mirror_points(&mut t, &vec![ad; q], "oh");
                (rp, al, t.challenge_field_vec("oh-rho", n))
            };
            // Honest sum over the TRUE (corrupted) tables.
            let mut sum = ZERO;
            let mut expect = ZERO;
            for qq in 0..q {
                let r = &r_points[qq];
                let rbar = crate::mirror_point(r);
                let comp = &bad[qq];
                // True MLE rows: ẽ_j(r) = Σ_k eq(r, k)·comp(k, j).
                let true_row = |pt: &[Gf128]| -> Vec<Gf128> {
                    let eq = magnetar_field::EqBits::build(pt).values;
                    (0..(1usize << n))
                        .map(|j| {
                            let mut acc = ZERO;
                            for k in 0..(1usize << ad) {
                                acc += mul(eq[k], comp.table[k + j * (1usize << ad)]);
                            }
                            acc
                        })
                        .collect()
                };
                let rows = true_row(r);
                let rows_bar = true_row(&rbar);
                let eq_rho = magnetar_field::EqBits::build(&rho).values;
                for j in 0..(1usize << n) {
                    sum += mul(eq_rho[j], mul(alphas[qq], mul(rows[j], rows_bar[j])));
                }
                expect += mul(alphas[qq], crate::mirror_pi(r));
            }
            if sum != expect {
                failures += 1;
            }
        }
        assert!(
            failures >= 15,
            "the batched identity must fail the corrupted batch (got {failures}/16)"
        );
        // The same probe over the honest components always passes.
        for _ in 0..16 {
            let (r_points, alphas, rho) = {
                let mut t = magnetar_hash::Transcript::new("oh", &[b"test"]);
                let (rp, al) = crate::sample_mirror_points(&mut t, &vec![ad; q], "oh");
                (rp, al, t.challenge_field_vec("oh-rho", n))
            };
            let mut sum = ZERO;
            let mut expect = ZERO;
            for qq in 0..q {
                let r = &r_points[qq];
                let rbar = crate::mirror_point(r);
                let comp = &comps[qq];
                let true_row = |pt: &[Gf128]| -> Vec<Gf128> {
                    let eq = magnetar_field::EqBits::build(pt).values;
                    (0..(1usize << n))
                        .map(|j| {
                            let mut acc = ZERO;
                            for k in 0..(1usize << ad) {
                                acc += mul(eq[k], comp.table[k + j * (1usize << ad)]);
                            }
                            acc
                        })
                        .collect()
                };
                let rows = true_row(r);
                let rows_bar = true_row(&rbar);
                let eq_rho = magnetar_field::EqBits::build(&rho).values;
                for j in 0..(1usize << n) {
                    sum += mul(eq_rho[j], mul(alphas[qq], mul(rows[j], rows_bar[j])));
                }
                expect += mul(alphas[qq], crate::mirror_pi(r));
            }
            assert_eq!(sum, expect, "the honest batch must satisfy the identity");
        }
    }
}
