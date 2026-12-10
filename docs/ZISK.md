# The zisk study — the technique-transplant map

This note is the complete accounting of the **zisk zkVM** (Polygon
Hermez, `0xPolygonHermez/zisk`, v1.4.0-alpha, cloned at the working
tree next to this repository) as a source of efficiency techniques for
Magnetar, per the directive: *take the best parts from zisk, all parts
post-quantum*. It records what was transplanted (the 0.18.0 pass),
what was already present, what is queued with zisk's own measured
anchors, and what was rejected because it is **not post-quantum** —
with the honest measurement of each on this repository's 2-vCPU
development container.

Magnetar and zisk sit on different algebra: zisk proves over
**Goldilocks** with PIL2 buses and a pilfflonk final proof;
Magnetar proves over the **GF(2^128) tower** with sum-check-based
memory arguments + a BLAKE3/SHA3 hash-based PCS. Everything below is
therefore an *architecture-level* transplant — the parts that are
field-agnostic — and every piece that survived into 0.18.0 keeps
Magnetar's discipline: **standard hashes only** (BLAKE3 commitments,
SHA3-256 Fiat–Shamir), no elliptic curves anywhere, proofs
**byte-identical** to the sequential kernels at every thread count
(the verifier is unchanged; the tamper suite stays meaningful).

## What zisk is, in one screen

zisk executes RV64 ELF as a 3-register custom ISA (a, b, c + flag; one
uniform step shape, 62 Goldilocks cells/step in Main), splits the trace
into **2^18-step chunks**, and proves fixed-size **AIR instances**
(2^22-row Main segments × 4 lanes = 2^24 steps; Memory 2^22×4; Keccakf
2^21; arith/binary/mem-align sub-machines) connected by **buses** (a
LogUp-style permutation check over the operation/memory buses), with
the ROM committed once per program (a multiplicity histogram — one bus
lookup per step), **FROPS tables** for hot (op, a, b) triples
(measured: −47% circuit area over 103 Ethereum mainnet blocks, 44.3%
of arith/binary op instances eliminated), and a **count → plan →
witness** pipeline that overlaps witness generation with execution
(chunk hooks). Distributed proving runs a three-phase protocol
(contributions → per-airgroup partial proofs → a greedy arity-2/3
**aggregation tree** where workers keep folded sets resident and only
sibling proofs travel). The default commitment hash family is
**Blake3** (arity-2 Merkle); the final PLONK compression is
elliptic-curve based (skipped below — not post-quantum).

Measured anchors quoted throughout: 102 Msteps/s Rust emulator
(34.3 clocks/step @3.5 GHz); ~390–400 Msteps/s per ASM pass (MT, MO,
RH run concurrently); 41,513 cells per Keccak-f; 5,488 per
Goldilocks-Poseidon2 permutation; 11 cells per dual-packed RAM read,
18 per write, 11 per ROM read; registers proven locally in Main with
2^22-step flush windows; proofman STARK params n_bits 16–18, blowup
16, 51–54 queries, 22–27-bit grinding.

## Part 1 — transplanted in 0.18.0 (the parallel pass)

zisk's most pervasive engineering property is **rayon everywhere**:
every per-item pass in the executor, witness fill, commitment, and
fold pipeline is parallel with disjoint ownership, and the protocol's
byte-ordering discipline is kept by making every parallel reduction
order-free. Magnetar's proving stack was already substantially
parallel (the VS window pass, the discharge's group folds, the
engine's fused round messages), but a 1-thread vs 2-thread phase
profile of `magnetar-bench-erc20` at 2^12 showed the memory-checking
twists, the witness fill, and the proof-of-work grinding running at
**1.0×** — fully serial. The 0.18.0 pass fixes exactly those, each
with a bit-identity test:

1. **The address-sharded two-pass scan** (`magnetar-memory/linear.rs`,
   the twist k-rounds) — zisk's memory counters are address-sharded
   with per-chunk tallies and a paged offsets table so the witness
   fill splits into disjoint ranges. The sum-check analogue: the
   per-cycle loop of a memory-checking round is a running
   (insert, read) accumulation over time — pass A tallies each
   chunk's per-key insert totals in parallel, a tiny base scan turns
   them into per-chunk accumulator bases (exactly the sequential
   scan's state at each chunk boundary), and pass B replays each
   chunk with the original in-order semantics on top of its base.
   Every round-message accumulator XOR-reduces across chunks —
   byte-identical at every thread count (tested by
   `parallel_dispatch_byte_identity` at n = 12 against a scan-level
   reference; a real ordering bug in the strict-prefix base was
   caught and fixed by exactly that test).
   Measured at 2^12: `port-k-rounds` 18.7 → 14.6 ms (1.28×),
   `tw-port-read` 15.4 → 12.6 ms (1.22×), `tw-port-write`
   10.9 → 9.0 ms (1.21×). The same treatment covers the port
   j-rounds' pair loop, the bus-Φ and Ψ k-rounds, the one-hot
   per-round scan, the `LTW` suffix sums, the `D_o` masked dots, and
   the `inc_final` select-fold (all chunk-reduced, order-free).
2. **The parallel witness fill** (`magnetar-zkvm/protocol.rs`) —
   zisk fills memory rows in parallel ranges with disjoint row
   ownership and per-thread scratch. Magnetar's witness build now
   splits the SIMD-instance loop the same way: every instance owns a
   disjoint `w128`-word block of the packed witness, each worker
   keeps a private row scratch (`witness_row_bits` clears it first),
   and the direct-segment bit-extraction splits on the same
   instance-disjoint boundaries. Measured: `1-execute+witness`
   27.5 → 20.8 ms (1.32×) at 2^12.
3. **The parallel proof-of-work grind** (`magnetar-hash`) — the BEEP
   layer's threshold grinding ran a strictly sequential least-nonce
   search. The 0.18.0 grind runs the **batched block scan**: one
   batch is `workers × block` consecutive nonces, each worker scans
   its block in order and reports its block's least passing nonce,
   and the batch reduces to the minimum — the first batch containing
   any hit contains the global least nonce (every nonce in a later
   batch is strictly larger), so the result is **exactly the
   sequential least nonce**, byte-identical at every thread count
   (tested by `parallel_grind_byte_identical` at 0–13-bit
   thresholds). Measured: 20 grinds at 12 bits 34.1 → 22.7 ms
   (1.50×).
4. **The parallel dispatch discipline** — every parallelized kernel
   keeps a sequential path below a measured threshold (per-cycle work
   is a handful of CLMULs; below ~2k positions the dispatch overhead
   dominates), so 1-thread builds are byte- and time-identical to the
   pre-0.18.0 kernels.

**The honest 2-vCPU verdict.** On this session's host (2 cloud Xeon
cores, the development container), the end-to-end erc20 number is
**noise-bound**: interleaved A/B medians of 11,438 (0.17.0) vs
11,173 (0.18.0) cycles/s at 2^12 — statistically indistinguishable
(±5% band), because the phases this pass parallelizes are ~15% of the
wall clock and the rest is already-parallel, memory-bound, or
protocol-sequential work. The value of the pass is (a) the measured
per-phase ratios above, (b) the parallel efficiency now scaling past
2 cores — the k-round/j-round/onehot/grind/witness kernels use every
worker on a bigger host — and (c) the byte-identity test harness,
which is the precondition for parallelizing anything at all in a
Fiat–Shamir protocol. One attempted transplant was measured and
**reverted**: the discharge word-fold (per-group intra-parallelism)
targets a pass whose 2.6M pattern-visits are random reads into a
42 MB packed table — memory-bandwidth-bound, not core-bound — and the
nested dispatch only added overhead.

## Part 2 — already present (verified against the zisk source)

* **The ROM as a multiplicity-indexed public table** — zisk's
  indexed/packed Main rows (per-pc instruction columns in a shared
  table, rows carry a pc index) are already Magnetar's shape: the
  instruction bus, the transition table, and the routing selectors
  are public tables keyed by the fetch address (paper §5.4/§5.5,
  `magnetar-zkvm/src/rom.rs`) — no witness column carries ROM
  constants.
* **BLAKE3 as the default commitment hash** — zisk's default family
  is Blake3 (arity-2 Merkle) over the STARK side; Magnetar commits
  with BLAKE3 and Fiat–Shamirs with SHA3-256 — the paper's
  standard-hashes requirement, and the same choice zisk made for its
  fast path.
* **Chunked, segment-parallel streaming with a shared root** —
  zisk's minimal-trace chunking (2^18-step chunks, start-state
  snapshots, `ChunkHook` overlap) maps to Magnetar's streaming
  ladder (checkpoints → rayon segments → shared root discharge);
  the segment prover is deterministic-from-cursor (PERFORMANCE.md
  R7), which is zisk's "jump to any chunk's start state" property.
* **The count → plan → witness shape** — Magnetar's keygen sizes the
  instance geometry from the program, and the witness fill is a
  separate pass after execution, exactly the phase split zisk uses.
* **One uniform step shape** — zisk's 62-cells/step Main is the same
  design instinct as the paper's uniform per-cycle circuit with
  one-hot dispatch (the Hotwire layer).

## Part 3 — queued, with zisk's measured anchors

These are the parts where zisk's *measured* wins say Magnetar's
remaining algorithmic gap lives (the 2-vCPU host's serial floor is
not the bottleneck; these are):

1. **FROPS — the frequent-op table** (zisk's biggest single win:
   −47% circuit area, 44.3% of arith/binary op instances eliminated
   over 103 mainnet blocks, 8.3 G steps). The transplant shape: a
   fixed committed table of hot (opcode-class, boxed-operand) →
   result entries with a multiplicity argument; covered cycles skip
   the per-cycle ALU constraint evaluation (the adder carry chain)
   in the VS outer and route through a table-MLE evaluation instead.
   This is a circuit-level change (new claims, verifier-visible) —
   the natural next release after the protocol-level layers settle.
2. **Dual-memory lane packing** (zisk: 22 cells/lane → 11/read,
   18/write by pairing R+R or W+R accesses to the same address into
   one lane). The Magnetar analogue pairs cycles in the memory
   argument to halve the twist's T — a verifier-visible protocol
   change to the twist statement.
3. **The cheap aggregation tree** (zisk: arity-2/3 resident-set
   folding, only sibling proofs travel — the three-phase distributed
   protocol). Magnetar's streaming root is 0.7–1.1 s of a 1.5–2.9 s
   prove at 2^13–2^14 (38–44%): the root discharge re-derives over
   the full-width packed table where zisk folds *proofs*. A
   fold-the-claims root (the IVC layer's tree shape applied to the
   mosaic terminals) is the structural fix — the documented
   roadmap item ("per-segment independent discharges → batched
   terminals") is one step in that direction.
4. **The waterfall executor** (zisk: every thread executes the whole
   program, thread i records chunks with `chunk_id % threads == i` —
   zero synchronization) and the ASM emulator's three concurrent
   passes. Magnetar's interpreter is 4% of the wall clock at 2^12 —
   queued behind the algorithmic items.
5. **Per-air instance ladders + `proofval` gating** (zisk's alias
   AIRs at many sizes, unused ones switched off at proof time) —
   maps to the mosaic component ladder; relevant once FROPS-style
   tables make per-component sizing matter.

## Part 4 — rejected: not post-quantum

* **The final PLONK / pilfflonk compression** — elliptic-curve
  (BN254); explicitly out of scope for this stack. zisk itself keeps
  the STARK side hash-based (Blake3/arity-2) — that part is the
  transplantable one, and Magnetar's whole stack is already the
  hash-only analogue, recursion included (the tree-IVC fold verifies
  proofs with the same SHA3 transcript discipline).
* **Poseidon/Poseidon2 as the commitment hash** — SNARK-friendly but
  not a *standard* hash; the paper's requirement (and this
  directive's "all parts post-quantum" in the strongest sense:
  standard, well-scrutinized) keeps BLAKE3 + SHA3.
* **LtHash challenge derivation / Goldilocks arithmetic** — zisk's
  homomorphic accumulation and its field are tied to the pilfflonk
  wrap; not applicable to a tower-field sum-check stack.

## Reproducing the 0.18.0 numbers

```sh
cargo test --release                       # includes the byte-identity tests:
                                           #   twist::tests::parallel_dispatch_byte_identity
                                           #   linear::cum_tests::chunked_cum_matches_sequential
                                           #   hash::tests::parallel_grind_byte_identical
cargo run --release -p magnetar-cli --bin magnetar-bench-erc20 -- 12
cargo run --release -p magnetar-cli --bin magnetar-bench-big -- 13
cargo run --release -p magnetar-cli --bin magnetar-bench-stream -- 14 stream
# The 1-thread vs 2-thread phase profile:
RAYON_NUM_THREADS=1 MAGNETAR_TIME=1 cargo run --release -p magnetar-cli --bin magnetar-bench-erc20 -- 12
MAGNETAR_TIME=1 cargo run --release -p magnetar-cli --bin magnetar-bench-erc20 -- 12
```

All numbers above are from the 2-vCPU development container; treat
±10% as noise for end-to-end walls (the interleaved A/B medians in
Part 1 are the carefully measured pair).
