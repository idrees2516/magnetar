//! Print the least-work DEEP ladder parameters for the profile geometries.

fn main() {
    for k in [1usize, 2, 3, 4] {
        for n_total in [12usize, 14, 16, 18, 20, 22] {
            match magnetar_pcs::deep_ladder(k, n_total, 120.0) {
                Ok((params, lines)) => {
                    let l = &lines[0];
                    println!(
                        "k={k} n_total={n_total}: m={} fold_grind={:?} bind={} bind_grind={:?} q_grind={:?} | sample_bits={:.0} fold_err_bits={:.0}",
                        params.samples,
                        match params.fold_grind {
                            magnetar_pcs::deep::Grind::Bits(b) => format!("{b} bits"),
                            magnetar_pcs::deep::Grind::Below(t) => format!("below {t}"),
                            magnetar_pcs::deep::Grind::Off => "off".to_string(),
                        },
                        params.bind_points,
                        params.bind_grind,
                        params.query_grind,
                        l.sample_bits,
                        l.fold_error_bits
                    );
                }
                Err(e) => println!("k={k} n_total={n_total}: ERROR {e}"),
            }
        }
    }
}
