//! Differential harness: run a deterministic random sum-check through the
//! engine and print every round message. Run under MAGNETAR_SIMD=scalar and
//! MAGNETAR_SIMD=avx512, diff the outputs — any difference is the scalar
//! fallback bug.

use magnetar_field::{mul, Gf128};
use magnetar_sumcheck::public::EqFactor;
use magnetar_sumcheck::{BindOrder, SumcheckProver, SumcheckSpec, Term};

/// Deterministic xorshift RNG (bit-identical across runs and profiles).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn gf(&mut self) -> Gf128 {
        Gf128(((self.next() as u128) << 64) | (self.next() as u128))
    }
}

fn main() {
    let mode = std::env::args().nth(1).unwrap_or_else(|| "plain".into());
    let m = 8usize;
    let n = 1usize << m;
    let mut rng = Rng(0xdecafbad12345678);
    // Dense factors: some bit-valued, some generic field-valued.
    let d0: Vec<Gf128> = (0..n).map(|_| Gf128((rng.next() & 1) as u128)).collect();
    let d1: Vec<Gf128> = (0..n).map(|_| Gf128((rng.next() & 1) as u128)).collect();
    let d2: Vec<Gf128> = (0..n).map(|_| rng.gf()).collect();
    let tau: Vec<Gf128> = (0..m).map(|_| rng.gf()).collect();
    // Claim = the true sum (computed with field mul through the scalar path).
    let mut claim = Gf128(0);
    for i in 0..n {
        claim += mul(d0[i], mul(d1[i], d2[i]));
    }
    let spec = SumcheckSpec {
        num_vars: m,
        dense: vec![d0, d1, d2],
        public: vec![Box::new(EqFactor::new(tau.clone()))],
        terms: vec![Term {
            coeff: Gf128(1),
            dense: vec![0, 1, 2],
            public: vec![0],
        }],
        claim,
    };
    let (prover, order, bits) = match mode.as_str() {
        "plain" => {
            let p = SumcheckProver::new(&spec, BindOrder::Increasing);
            (p, BindOrder::Increasing, vec![false, false, false])
        }
        "bits" => {
            let p = SumcheckProver::with_dense_bits(
                &spec,
                BindOrder::Increasing,
                vec![true, true, false],
            );
            (p, BindOrder::Increasing, vec![true, true, false])
        }
        _ => panic!("unknown mode"),
    };
    let _ = bits;
    let mut prover = prover;
    let mut t = magnetar_hash::Transcript::new("diff", &[b"x"]);
    for r in 0..m {
        let msg = prover.message();
        println!("round {r}: {:?}", msg.0);
        let ch = t.challenge_field("ch");
        prover.fold_msg(&msg, ch);
    }
    let (claims, running) = prover.finish();
    println!("claims: {claims:?}");
    println!("running: {running:?}");
    println!("kernel: {:?}", magnetar_field::avx::detect());
}
