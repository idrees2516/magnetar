# Hotwire in Magnetar — the contributions map

*Dao, Thaler, Wambsgans — "Hotwire: Linking zkVM Tables without
Fingerprints" (ePrint 2026/3226), applied to this stack. This note maps
every contribution of the paper to its disposition here: implemented,
not applicable (with the reason), or the migration path if the
precondition is ever added.*

## Implemented — the mirror one-hot check (paper §4, Lemmas 4.1–4.2)

Magnetar's one-hot machinery (the Frobenius-refined Δ\* collision check
plus the separate sum-to-one argument) is replaced end-to-end by the
paper's mirror identity, in the batched form:

```text
Σ_j eq(ρ, j) · Σ_q α_q · Â_q(r_q, j) · Â_q(r̄_q, j) = Σ_q α_q · π_wq(r_q)
with  r̄ = 1 + r   (char 2),   π_w(r) = Π_h r_h·(1 + r_h)
```

What changed, per the paper's Table 2 (the "Frobenius collision" row vs
the "Mirror identity" row):

| Property | Δ\* (before) | Mirror (after) |
|---|---|---|
| Row degree of the sum-check | 4 (eq × Â³) | **3** (eq × Â × Ā) |
| Round message | 5 field elements | **4** |
| Degree in the mirror point `r` | `3w` | **`2w`** |
| Requires bit-valued entries | yes | **no** (the identity pins every entry) |
| Separate Hamming-weight check | yes (`tw-st1`, BinaryTwist) | **no** (char 2: rejects `e = 0` via the nonzero claim `π_w(r)`) |
| Resampling | yes (`c_h = 1+r_h+r_h² = 0` case) | **never** (`r̄` is always defined) |
| Evals per chunk | 2 (`r`, `r'`) | 2 (`r`, `r̄` — but both derive from one draw) |
| Prover kernel | ~12 CLMULs/position | **~7 CLMULs/position** |

Plus the batching (§4.2): all `Q` components of one instance (the
register Twist's `Q = 3` read/write components, the RAM Twist's `Q = 2`,
the bytecode Shout's fetch components) share ONE degree-3 sum-check with
per-component coefficients `α_q` — one fold pass, one suffix eq table,
one transcript schedule — where the stack previously ran `Q` separate
Δ\* sum-checks and `Q` separate sum-to-one sum-checks.

### The soundness accounting (per instance)

The per-component defect polynomial is nonzero of degree `≤ 2w` in
`r_q` (Lemma 4.1), the `α_q` keep component defects from cancelling
(Lemma 4.2), and the sum-check rounds are degree 3. For the register
Twist (`Q = 3`, `w = 6`, `n` cycle variables) the interactive error is
bounded by

```text
before:  3·(18 + 5n)  +  3·(2·(6+n))   =  (90 + 21n)/|F|   (Δ* + st1)
after:   3·2·6 + 3 + n + 3n            =  (39 + 4n)/|F|    (batched mirror)
```

— every term strictly smaller, one sub-argument deleted outright, and
`e = 0` (the weight-0 defect the old pair could only see through st1)
is rejected directly by the nonzero claim. The `mirror_pi` degenerate
case (`π_w(r) = 0` requires some `r_h ∈ {0,1}`, probability
`w·2^{-127}`) matches the standard Schwartz–Zippel slack and is not
grindable in practice (≈2^127 transcript re-derivations).

The layered soundness is unchanged in shape: the sum-check runs on the
leniently extracted rows (the prover never panics on malformed
witnesses), and the terminal claims at `(r_q, r*)` and `(r̄_q, r*)`
bind the extraction to the committed components at the PCS opening —
exactly the role st1's terminal claims played before.

### Measured (this session's 2-vCPU host, cpi=1, committed harnesses)

| T | 0.16.0 cycles/s | 0.17.0 cycles/s | speedup | proof before → after |
|---|---|---|---|---|
| 2^10 | 9,958 | 10,296 | +3.4% | 388.7 → 380.6 KiB |
| 2^11 | 11,037 | 11,450 | +3.7% | 434.6 → 426.0 KiB |
| 2^12 | 11,315 | 12,174 | +7.6% | 483.0 → 473.9 KiB |
| 2^13 | 11,534 | 12,603 | +9.3% | 533.9 → 524.2 KiB |

The phase anatomy at 2^12 (MAGNETAR_TIME=1, three runs each): the
one-hot layer (`tw-st1` + `tw-onehot`, both twists) **13.1 ms → 5.4 ms
(−59%)**; end-to-end prove at the same size 370–403 ms → 340–351 ms.
The erc20-mixed-block workload: 10,976 → 11,081–11,184 cycles/s at
2^12 (+1–2%; the workload is dominated by constraint/PCS work the
one-hot layer does not touch). The verifier is unchanged (~14 ms).

## Implemented — two wrap soundness fixes the new transcripts exposed

The mirror check's different challenge stream re-sampled the
dual-rate wrap's consistency positions, which exposed two latent bugs
in the existing code (both pre-dating this release; the old transcript
simply never drew the triggering shapes):

1. **`verify_multi_batched` copath overwrite** (`magnetar-hash`): when
   two revealed groups are siblings of each other (e.g. covering
   groups `[0, 1, 2, 4, 5, …]` — the pairs 0/1 and 4/5), the copath's
   committed leaf digest was inserted OVER the freshly hashed revealed
   values, leaving those groups' revealed values unbound to the root: a
   tamper at any unsampled position of a sibling-adjacent group
   derived the original root and passed. Fixed by insertion order —
   copath first, group digests second — with the regression test
   `multi_batched_binds_sibling_adjacent_groups` (which tampers every
   unsampled position of every revealed group).
2. **The wrap's spot-check positions were prover-chosen**
   (`magnetar-zkvm::wrap`): `verify_wrap` took the consistency indices
   from the proof instead of re-deriving them from the transcript, so a
   prover could compare the two commitments exactly where they agree.
   The verifier now re-derives each position with the prover's
   interleaved `challenge_index`/`absorb` schedule and checks equality.

## Not applicable — the bus replacement (paper §5)

Hotwire's headline contribution replaces the **fingerprint bus** of
multi-table zkVMs (OpenVM/SP1/Ziren/Ceno/leanVM) with one-hot pointers
and a cycle-permutation state link. Magnetar has no bus to replace: it
is a single time-ordered trace (like Jolt, the paper's own reference
point for this architecture — "Jolt and Magnetar need no bus because
they prove a single trace ordered by time"), and its tables link
through the committed one-hot components directly. The paper's §8 makes
the same observation: *"Precompiles in zkVMs ordered by time: Jolt and
Magnetar order their traces by time… Hotwire could add precompiles to
such a zkVM as separate tables whose steps link to the main trace
through cycle pointers"* — i.e. this contribution becomes relevant here
only if/when precompile tables are added; the cycle-pointer state link
(§5.3) is the designated mechanism, and this note marks the entry
point (`magnetar-memory`'s component plumbing is shaped for it).

## Not applicable — aligned-window block pointers (paper §5.2, Eq. 7)

The `χ_ℓ` window form gives one pointer per aligned block of
consecutive cells (leanVM's KECCAK touches 26 cells as 5 singles + 3
blocks → 8 pointers). Magnetar's memory is **word-addressed** (RAM:
8-bit word addresses; registers: 6-bit indices) and every instruction
accesses single cells — there are no block accesses to fold. The
contribution is implemented in spirit (the batched check shares the
suffix eq table across components exactly as the block form shares the
high-chunk product); the `χ_ℓ` machinery itself becomes worth adding
only if a precompile with block-shaped memory access (a hash
permutation over consecutive words) lands — at which point Equation
(7) drops into `prove_onehot_batched_linear` as an extra linear form
on the lowest chunk of the address.

## Deferred — reading copied values through pointers (paper §2.4)

Hotwire's read-through-pointers removes committed columns that only
copy values stored elsewhere (leanVM drops 7.27M committed elements
this way). Magnetar's equivalent copies are the register-index slices
and the address columns of the CPU circuit, currently bound to the
memory components by the Ψ-sum-checks. Removing them means reading the
indices through the fetch pointer from the ROM (as leanVM's XOR reads
its offsets through `σ_bc`) — a circuit-and-router restructuring that
would delete the Ψ layer at the cost of a new ROM-column layout. It is
the largest remaining Hotwire item for this stack and is deliberately
not attempted in 0.17.0 (the risk/benefit does not beat the protocol
simplification landed here); the migration path is documented above
and in the paper's §6 ("Reads through the bytecode pointer").

## What the paper's leanVM numbers say about the ceiling

Hotwire's own evaluation (its §7, Table 7) attributes 15–23% of
proving time to the link layer it replaces, in a system where the bus
was 10% of proving time and everything the link touches was ~40%.
Magnetar's one-hot machinery was a smaller share (the `tw-st1` +
`tw-onehot` phases were ~3.5% of proving at 2^12), so the end-to-end
gain here (+3–9% across the ladder) is consistent with the paper's
ceiling analysis: the batched mirror check captures the same
logarithmic-error and committed-element direction within a
single-trace architecture that never had the bus's linear loss to
begin with.
