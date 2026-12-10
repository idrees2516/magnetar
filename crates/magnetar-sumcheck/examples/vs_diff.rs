//! Differential: replicate the Virtual Spartan BIN outer sum-check shape
//! (eq·(az·bz + cz) over bit tables, HighBitsFirst) and compare kernels.

use magnetar_field::{Gf128, ONE};
use magnetar_sumcheck::public::EqFactor;
use magnetar_sumcheck::{BindOrder, SumcheckProver, SumcheckSpec, Term};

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
}

fn main() {
    // joint vars: s instance bits on top, row vars below (like the paper).
    let s = 2usize;
    let row_vars = 6usize;
    let m = s + row_vars;
    let n = 1usize << m;
    let mut rng = Rng(0xfeedface12345678);
    let az: Vec<Gf128> = (0..n).map(|_| Gf128((rng.next() & 1) as u128)).collect();
    let bz: Vec<Gf128> = (0..n).map(|_| Gf128((rng.next() & 1) as u128)).collect();
    let cz: Vec<Gf128> = (0..n).map(|_| Gf128((rng.next() & 1) as u128)).collect();
    let tau: Vec<Gf128> = (0..m).map(|_| Gf128(rng.next().into())).collect();
    let mut claim = Gf128(0);
    for i in 0..n {
        // eq(tau, b_i) with b_i = i's bits
        let mut e = ONE;
        for (j, &t) in tau.iter().enumerate() {
            let bit = ((i >> j) & 1) as u128;
            e = magnetar_field::mul(e, if bit == 1 { t } else { ONE + t });
        }
        claim += magnetar_field::mul(e, magnetar_field::mul(az[i], bz[i]) + cz[i]);
    }
    let spec = SumcheckSpec {
        num_vars: m,
        dense: vec![az, bz, cz],
        public: vec![Box::new(EqFactor::new(tau))],
        terms: vec![
            Term {
                coeff: ONE,
                dense: vec![0, 1],
                public: vec![0],
            },
            Term {
                coeff: ONE,
                dense: vec![2],
                public: vec![0],
            },
        ],
        claim,
    };
    for mode in ["bits", "plain"] {
        let mut prover = if mode == "bits" {
            SumcheckProver::with_dense_bits_auto_window(
                &spec,
                BindOrder::HighBitsFirst { high: s },
                vec![true, true, true],
            )
        } else {
            SumcheckProver::new(&spec, BindOrder::HighBitsFirst { high: s })
        };
        let mut t = magnetar_hash::Transcript::new("diff2", &[b"x"]);
        println!("== mode {mode} ==");
        for r in 0..m {
            let msg = prover.message();
            println!("round {r}: {:?}", msg.0);
            let ch = t.challenge_field("ch");
            prover.fold_msg(&msg, ch);
        }
        let (claims, running) = prover.finish();
        println!("claims {claims:?} running {running:?}");
    }
    println!("kernel: {:?}", magnetar_field::avx::detect());
}
