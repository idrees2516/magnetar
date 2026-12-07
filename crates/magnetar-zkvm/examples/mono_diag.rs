//! Diagnostic: monolithic end-to-end prove/verify across sizes to isolate
//! the DEEP-layer failure geometry.

use magnetar_pcs::PcsParams;
use magnetar_zkvm::{keygen_with, prove, verify, PublicInput};
use std::time::Instant;

fn enc_i(imm: u32, rs1: u32, funct3: u32, rd: u32, op: u32) -> u32 {
    ((imm & 0xfff) << 20) | (rs1 << 15) | (funct3 << 12) | (rd << 7) | op
}

fn enc_b(imm: i32, rs2: u32, rs1: u32, funct3: u32) -> u32 {
    let imm = imm as u32;
    (((imm >> 12) & 1) << 31)
        | (((imm >> 5) & 0x3f) << 25)
        | (rs2 << 20)
        | (rs1 << 15)
        | (funct3 << 12)
        | (((imm >> 1) & 0xf) << 8)
        | (((imm >> 11) & 1) << 7)
        | 0x63
}

fn alu_program() -> Vec<u32> {
    vec![
        enc_i(32, 0, 0, 1, 0x13),
        enc_i(-1i32 as u32, 1, 0, 1, 0x13),
        enc_i(1, 0, 0, 2, 0x13),
        (2 << 20) | (1 << 15) | (3 << 7) | 0x33,
        (3 << 20) | (1 << 15) | (4 << 7) | 0x33,
        (4 << 20) | (1 << 15) | (5 << 7) | 0x33,
        enc_b(-20, 0, 1, 1),
        enc_i(0, 5, 0, 10, 0x13),
        0x0000_0073,
    ]
}

fn main() {
    for log2_t in [8usize, 9, 10, 11, 12] {
        let t = 1usize << log2_t;
        let prog = alu_program();
        let (pk, vk) = keygen_with(
            prog.clone(),
            t,
            2,
            PcsParams::default(),
            magnetar_cpu::WITNESS_LAYOUT::DEFAULT_CPI,
        );
        let trace = magnetar_cpu::interp::execute(&pk.program, &[], t);
        let out = trace.final_state.output;
        let pub_in = PublicInput {
            input: vec![],
            output: out,
        };
        let t0 = Instant::now();
        let proof = prove(&pk, &pub_in);
        let prove_ms = t0.elapsed().as_secs_f64() * 1e3;
        let t1 = Instant::now();
        let ok = verify(&vk, &pub_in, &proof);
        let verify_ms = t1.elapsed().as_secs_f64() * 1e3;
        let verdict = match ok {
            Ok(()) => "OK".to_string(),
            Err(e) => format!("FAIL: {e}"),
        };
        println!(
            "T=2^{log2_t:<3} prove={prove_ms:8.1}ms verify={verify_ms:6.1}ms {verdict}"
        );
    }
}
