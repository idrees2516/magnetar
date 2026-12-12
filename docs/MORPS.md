# The MORPS study — the technique-transplant map

This note is the complete accounting of **MORPS** (Minimal Overhead
Recursive Proof System, `idealgroup/MORPS`, cloned at the working tree
next to this repository) as a source of efficiency techniques for
Magnetar, per the directive: *clone this repo and fetch all the best
parts which could improve our efficiency and security — it has a
similar philosophy and a similar stack*. It records what was
transplanted (the 0.19.0 pass), what was already present, what is
queued with MORPS's own measured anchors, and what was rejected — with
the honest measurement of each on this repository's 2-vCPU development
container.

The stacks really are siblings. MORPS proves Keccak-f[1600] as a
25-sumcheck GKR chain over **F₂₁₂₈ with CLMUL kernels**; Magnetar
proves RV64I over **GF(2¹²⁸) with CLMUL kernels**. MORPS's motto is
*one field type, one hash, and a verifier that is data*; Magnetar's
is *standard hashes only* (BLAKE3 commitments, SHA3-256 Fiat–Shamir,
no elliptic curves anywhere) — everything below keeps both
disciplines: **no non-post-quantum primitive enters**, and the
transplanted parts are byte-identical where the protocol is unchanged
(the tamper suite stays meaningful).

## What MORPS is, in one screen

MORPS proves batches of Keccak permutations with GKR-style chained
sumchecks over F₂₁₂₈ (`morps-iop`: an output layer, 23 interior χ
layers, a witness layer, chained through early-termination points over
a pattern-sumcheck trit engine with a streaming inverse-permutation
witness walk), commits the witness bits with a **zk-Ligero** polynomial
commitment over the LCH additive-NTT code (`morps-pcs`), hashes with
**one Keccak sponge** for Fiat–Shamir + Merkle + grinding
(`morps-hash`), and derives its own verifier as data — a tape
(`MORPSA20`) whose node order IS the Fiat–Shamir schedule, run by a
Rust interpreter, a decider, and a stock-`hashlib` Python
reproduction (`morps-core::interp`, `morps-decider`, `python/morpsa`).
Recursion is its end state: a level proves its children's verifiers
inside itself, each under the artifact it is given; deferred
evaluations (public matrices) leave as accumulator claims and are
decided once from CART files named by content hash.

## What was transplanted (0.19.0)

### 1. The cap-not-root commitment — the proof-size release

MORPS's `pcs-interface` §2 (`optimal_cap_depth`): **the commitment is
the tree's interior row, not the root.** The cap row — the `2^h`
subtree-root digests at height `h = ⌊log₂ queries⌋` — is absorbed as
the commitment; every opening walks only to its subtree's root and
checks against the row's entry; no root is computed or absorbed above
the row, and the prover skips hashing the top levels.

Magnetar's proof bytes were **91% evaluation argument** (the
`stats-breakdown` census at 2¹³: 487,024 of 536,816 B), and that
argument's dominant term is the per-(query, level) correlated path
walks — one `a_path` + one `c_path` per transition, per query, no
union dedup. The cap deletes the top `h` levels of every walk in
every tree of the fold chain:

| shape | 0.18.0 | 0.19.0 | delta |
|---|---|---|---|
| proof @ 2¹⁰ | 380.6 KiB | 278.5 KiB | **−26.8%** |
| proof @ 2¹¹ | 426.0 KiB | 312.4 KiB | **−26.7%** |
| proof @ 2¹² | 473.9 KiB | 348.7 KiB | **−26.4%** |
| proof @ 2¹³ | 524.2 KiB | 387.5 KiB | **−26.1%** |
| FastChunk eval tail | 62.8 KiB | 43.3 KiB | −31% |
| DeepWrap eval tail | 27.3 KiB | 17.8 KiB | −35% |
| wrapped artifact | 20,560 B | 21,360 B | +3.9% |

The wrapped artifact's +800 B is the honest cost: the wrap's deep
ring switch carries its level cap rows in-artifact (8 digests per
tree at q = 14 ⇒ h = 3, vs one root before) while its already-short
paths save only `q·2h·32` B per level — at the wrap's shape the cap
is net-negative. The dial (a per-consumer cap height that counts
in-artifact rows against path bytes — MORPS's own `optimal_cap_depth`
cost function does exactly this) is the queued follow-on; the
monolithic artifact, where the bytes are, wins 170:1.

Where it landed: `magnetar_hash::MerkleTree::{cap_row, open_capped,
verify_batched_capped, open_multi_capped, verify_multi_batched_capped}`
(the capped twins of the open/verify/multi-open family, with the
sibling-collision overwrite discipline preserved);
`magnetar_pcs::eval::{cap_height, PcsStatement::cap, level_caps}` (the
statement now carries the row; heights derive from public geometry on
both sides); the ring switch's own trees (`ring.rs`); the wrap's
consistency spot-checks (both openings land on the commitments' cap
entries — the chunk root no longer exists to check against); the IVC
and streaming paths (the multi-segment commitment is the split ring's
root-layer root as a one-digest cap — the degenerate `h = 0`).

Soundness is unchanged in shape: the cap rows are absorbed **before**
the query positions are drawn (the same fixed-before-challenge
discipline the roots had), and each opening's landing digest is
checked against its row entry exactly as the root walk did.

### 2. The Acc256 deferred-reduction discipline — the kernel pass

MORPS's `sumcheck-kernels` §2 (`Acc256`): a sum of products never
reduces per element — the **unreduced 256-bit carry-less halves
XOR-accumulate and reduce once per run** (reduction is F₂-linear, so
the fold is bit-identical), and the degree-2 round message needs
three pair products, not four: `y + z = K + x + w` with
`K = (a₁+d₁)(a₂+d₂)` the Karatsuba middle (MORPS's `hadamard` uses the
same identity). The degree-3 message is the two-level form: level 1
sends three products, level 2 five of the six outer products
(`q₁ = KA + x·a₃ + s₁·d₃`).

Magnetar's SIMD kernels reduced per element. The 0.19.0 pass rewrote
`imp512/imp256::{msg2, msg3, dot_vv}` (twelve full multiplies per
4-position block → eight, ten in-loop reductions → three), the scalar
`Acc256` type (`magnetar_field::Acc256`) with `par_dot_xor` and the
DEEP layer's `dot_tables`/`dot_halves`, the engine's scalar
`generic2_one`/`generic3_one` (the same Karatsuba forms), and the
discharge window's half sums (`window_message`). All messages are
**byte-identical** (the algebra is exact XOR reordering; the whole
243-test suite and the differential engine tests pin it), and the
ring-switch DEEP rounds measured −16% in the one quiet phase window.

The honest e2e note: on this 2-vCPU container the host noise (±5%
run-to-run, load spikes) is at or above the kernel-level gains — the
interleaved before/after medians moved ~1–3%, within noise. The CLMUL
counts per position are down 25–33% everywhere the kernels run; on a
quiet host the effect is expected to clear the noise floor.

### 3. Already present (verified against MORPS's forms)

MORPS's docs read as a checklist of techniques this repository had
already absorbed in 0.13–0.18, now cross-checked against their exact
forms:

- **Answers-before-challenge** (MORPS `beep-opening` §3.2): Magnetar's
  BEEP layer already draws every fold challenge *after* the prover's
  DEEP answers, behind threshold grinding (0.15.0).
- **The dropped middle coefficient** (`sum_round`: `c₁` recovered from
  `σ = m(0)+m(1)` in char 2): the DEEP rounds already ship
  `[h(0), h₂]` (0.16.0). The engine-wide generalization is queued
  (below).
- **The fused single-pass round kernel** (MORPS's `round_pass` —
  fold and next-message in one traversal): 0.16.0's fused-message
  kernel.
- **The eq-table build discipline** (`eq_double`'s one-multiply form,
  suffix-only tables): 0.13.0's `eq_build_fused` + the suffix-only
  eq slabs.
- **Small-value fast paths** (bit-valued products as selects): the
  engine's `Path::Bit*` classification.
- **Batched-leaf Merkle amortization** (one hash call per group of 8):
  `build_batched`/`BATCH_LEAF_WIDTH`.
- **The union copath multi-open** (MORPS's query sets count sibling
  dedup as a completeness convenience): the Canopy-class
  `open_multi` (0.14.0) — the capped twin preserves its
  revealed-digests-win overwrite discipline.
- **The prover-cost discipline** (`passes × entries × ns/entry`
  budgets, byte-identical proof files as the regression gate):
  0.13–0.18's release process; this note's kernel claims follow it.

### 4. Queued (the honest remainder, with anchors)

- **The sum-recovery round message, engine-wide** (MORPS `sum_round`):
  drop `c₁` from every round message, recovered from the running
  claim — the DEEP layer's form generalized to the engine, the
  twists, and the discharge. Byte accounting: the small components
  (twists, routers, VS, selectors) carry ~49 KiB of the 2¹³ proof;
  the drop removes one coefficient per round per sumcheck — a few
  KiB, worth taking with the next protocol-format change but not
  alone.
- **The eq-stripped round** (MORPS `eq_round`: the wire carries `q`,
  never `s = eq(τ,X)·q` — the public affine eq factor is free to the
  verifier): applies cleanly to the eq-weighted outers, but it
  changes the claim semantics (track `q(r)`) through the window and
  lockstep paths — a protocol restructure, queued with the next
  format bump.
- **Two challenges per squeeze digest** (MORPS `hash-function`: one
  digest = two 16-B challenges, `⌈k/2⌉` calls for `k` challenges):
  Magnetar's `challenge_field` uses only the first half of each
  SHA3-256 squeeze. Halves the squeeze permutations (the recursion
  circuit's transcript term is the dominant `Keccak` cost, at
  ~9,600 permutations per 2²² chunk in `docs/RECURSION.md` §3).
- **The wrap's cap-height dial**: count in-artifact cap rows against
  path bytes per consumer shape (MORPS's own cost function); at
  q = 14 the deep ring's optimum is h = 2, worth the −1 KB on the
  wrapped artifact.
- **The split ring's caps**: the split ring's per-segment cell trees
  keep roots this release (the multi-segment commitment is the
  degenerate one-digest cap); capping them needs its own height
  study at the streaming shapes.

### 5. Rejected or deferred (with reasons)

- **The zk-Ligero PCS and the one-hash stack**: replacing the
  affine-substitution PCS with Ligero (or BLAKE3 with Keccak) is a
  system re-design, not a transplant. The parts that ARE portable —
  the cap, the byte-table discipline, the transcript rules — are
  taken; the recursion argument for one-hash ("the verifier
  arithmetizes a single permutation") is recorded as the design
  north star for the `docs/RECURSION.md` verifier-guest.
- **The verifier-as-data tape** (`MORPSA20`, the decider, the
  Python reproduction): the highest-value *auditability* idea in the
  study — a second, independent implementation of the verifier,
  differentially tested. It is a new crate's worth of work with no
  cycles/s or bytes effect; queued behind the protocol work. The
  degree-audit gate (hidden degree ≤ 2) it enables is what a future
  zk-pads port would need.
- **zk-pads** ("one pad per sent element", protocols stay textbook,
  a compile step for the padded verifier): the crown jewel of
  MORPS's ZK design and the cheapest documented ZK-in-a-sumcheck
  architecture we have read — but Magnetar's committed layer is
  hash-based openings (no mask rows), so the port is a commitment
  restructure (MORPS's own `zk-lincheck` mask region + GRS coset
  query padding). Deferred until ZK is a release goal; the
  `(1, parity)` complementary-mask and block-triangular-simulator
  patterns are noted in this file for that day.
- **The twist identity** (`eq(p,·)^{2^i} = eq(p^{(i)},·)` on the
  cube — Frobenius powers as free wiring): noted for the
  verifier-guest circuit; no native hot path today.
- **The trit-phase χ prover, the streaming `StreamPair` lanes, the
  Four-Russians bit folds**: Keccak- and Ligero-shaped kernels
  without a Magnetar analogue. The bytetab pattern (dense weights
  against packed bits via 256-entry tables) remains a candidate for
  the twists' dense-format conversions if they resurface above the
  noise floor.

## The verification commands

```sh
cargo test --release --workspace                       # 243 tests
cargo run --release -p magnetar-cli --bin magnetar-bench-big -- 13
cargo run --release -p magnetar-cli --example stats-breakdown -- 13
cargo run --release -p magnetar-cli --bin magnetar -- profiles
cargo run --release -p magnetar-field --example kernel_bench -- 20
```
