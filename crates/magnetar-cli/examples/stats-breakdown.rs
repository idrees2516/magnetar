//! Print the per-component proof-stat breakdown at a trace length
//! (`cargo run --release -p magnetar-cli --example stats-breakdown -- 13`).
fn main() {
    let log2_t: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);
    let t = 1usize << log2_t;
    let enc_i = |imm: u32, rs1: u32, funct3: u32, rd: u32, op: u32| {
        ((imm & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | op
    };
    let enc_b = |imm: i32, rs2: u32, rs1: u32, funct3: u32| {
        let imm = imm as u32;
        (((imm >> 12) & 1) << 31)
            | (((imm >> 5) & 0x3f) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (funct3 << 12)
            | (((imm >> 1) & 0xf) << 8)
            | (((imm >> 11) & 1) << 7)
            | 0x63
    };
    let program = vec![
        enc_i(32, 0, 0, 1, 0x13),
        enc_i(-1i32 as u32, 1, 0, 1, 0x13),
        enc_i(1, 0, 0, 2, 0x13),
        (2 << 20) | (1 << 15) | (3 << 7) | 0x33,
        (3 << 20) | (1 << 15) | (4 << 7) | 0x33,
        (4 << 20) | (1 << 15) | (5 << 7) | 0x33,
        enc_b(-20, 0, 1, 1),
        enc_i(0, 5, 0, 10, 0x13),
        0x0000_0073,
    ];
    let (pk, vk) = magnetar_zkvm::keygen_with(
        program,
        t,
        2,
        magnetar_pcs::PcsParams::default(),
        magnetar_cpu::WITNESS_LAYOUT::DEFAULT_CPI,
    );
    let trace = magnetar_cpu::interp::execute(&pk.program, &[], t);
    let pub_in = magnetar_zkvm::PublicInput {
        input: vec![],
        output: trace.final_state.output,
    };
    let proof = magnetar_zkvm::prove(&pk, &pub_in);
    assert!(magnetar_zkvm::verify(&vk, &pub_in, &proof).is_ok());
    let stats = magnetar_zkvm::proof_stats(&pk, &proof);
    println!("{}", stats.report());
}
