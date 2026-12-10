//! Sweep split-ring geometries on the BEEP path to find the failing
//! (n_s, sigma, k) — isolating the DEEP tail failure.

use magnetar_field::{eq_coefficients, mul, phi_c, EqBits, Gf128};
use magnetar_hash::Transcript;
use magnetar_pcs::ring_split::{prove_ring_switch_split, verify_ring_switch_split, SplitGeometry};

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
    let mut rng = Rng(0xabcdef0123456789);
    // Parameter bisect: default is m=3, bind=2, fold_grind=12, bind_grind=8,
    // query_grind=8, target=120. Each line toggles one.
    let env_deep = std::env::var("SWEEP_M").ok().and_then(|s| s.parse().ok());
    let env_bind = std::env::var("SWEEP_BIND")
        .ok()
        .and_then(|s| s.parse().ok());
    let env_fg = std::env::var("SWEEP_FG").ok().and_then(|s| s.parse().ok());
    let env_target = std::env::var("SWEEP_TARGET")
        .ok()
        .and_then(|s| s.parse().ok());
    let env_qg = std::env::var("SWEEP_QG").ok().and_then(|s| s.parse().ok());
    let base = magnetar_pcs::deep::DeepParams {
        samples: env_deep.unwrap_or(3),
        bind_points: env_bind.unwrap_or(2),
        fold_grind: magnetar_pcs::deep::Grind::bits(env_fg.unwrap_or(12)),
        bind_grind: magnetar_pcs::deep::Grind::bits(8),
        query_grind: magnetar_pcs::deep::Grind::bits(env_qg.unwrap_or(8)),
        target_bits: env_target.unwrap_or(120.0),
    };
    println!(
        "params: m={} bind={} fg={} target={}",
        base.samples,
        base.bind_points,
        env_fg.unwrap_or(12),
        base.target_bits
    );
    let cases = [(10usize, 1usize, 1usize), (9, 2, 1), (11, 1, 1)];
    for (n_s, sigma, k) in cases {
        let geo = SplitGeometry::new(n_s, sigma, k);
        let params = magnetar_pcs::eval::PcsParams {
            k,
            queries: 10,
            deep: base.clone(),
            domain: format!("sweep-{n_s}-{sigma}-{k}"),
        };
        let n_total = geo.n_total();
        let packed: Vec<Gf128> = (0..(1u64 << n_total) as usize)
            .map(|_| Gf128((((rng.next() as u128) << 64) | rng.next() as u128)))
            .collect();
        let r_a: Vec<Gf128> = (0..n_total).map(|_| Gf128(rng.next().into())).collect();
        let r_b: [Gf128; 7] = std::array::from_fn(|_| Gf128(rng.next().into()));
        let c = eq_coefficients(&r_b);
        let eq_a = EqBits::build(&r_a).values;
        let mut y = Gf128(0);
        for (u, &p) in packed.iter().enumerate() {
            y += mul(eq_a[u], phi_c(p, &c));
        }
        let mut t = Transcript::new("split-ring", &[b"t"]);
        let proof = prove_ring_switch_split(&params, geo, &packed, &r_a, &r_b, y, &mut t);
        let mut tv = Transcript::new("split-ring", &[b"t"]);
        let vres = verify_ring_switch_split(&params, geo, &r_a, &r_b, y, &proof, &mut tv);
        println!(
            "n_s={n_s} sigma={sigma} k={k} n_total={n_total}: {}",
            match vres {
                Ok(()) => "OK".to_string(),
                Err(e) => format!("FAIL: {e}"),
            }
        );
    }
}
