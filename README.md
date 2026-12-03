# Blockfish · Astra 100L Cheese Race archive

Developed with GPT-6.2 Astra

**Selected Astra policy: S113, 178 pieces on fresh seed `10413043`.** The frozen cheese-robust control used 197 pieces on the same seed. The **lowest verified finish overall is 176 pieces**, recorded by the pre-existing frozen control in S107. Credit for 176 belongs to that control. These are native Blockfish simulation results under the Jstris-style 100L rules. The independent comparison gave no evidence that S113 achieves low scores more frequently.

| Saved result | Seed | Pieces | Nodes allowed per lock | Native input replay |
|---|---:|---:|---:|---|
| Frozen cheese-robust, best overall (S107) | 10407058 | **176** | 24,000 | [176](replays/frozen-176.json) |
| S113, first 64 pairs | 10413043 | **178** | 32,000 | [178](replays/s113-178.json) |
| Frozen control paired with that S113 finish | 10413043 | 197 | 32,000 | [197](replays/frozen-paired-197.json) |
| Frozen control, independent 128 pairs | 10413121 | **180** | 32,000 | [180](replays/frozen-confirm-180.json) |
| S113, independent 128 pairs | 10413129 | **180** | 32,000 | [180](replays/s113-confirm-180.json) |

The S107 minimum comes from a separate batch and budget. Selection prioritized the lowest replay-verified finish on fresh 3–9 seeds. S88 also recorded 178 with a candidate, alongside 178 by its paired control. S113 supplies a tied candidate minimum with a documented change in play, a 197-piece same-seed control and a full independent comparison.

## Paired evidence

Each row below is ordered **frozen control / S113**. The seed intervals follow their original order. Both arms completed all 192 games. CPU is measured process user plus system seconds. For the equal-CPU comparison, take the longest consecutive seed prefix each arm can afford under the lower total CPU allowance for that stage.

| Stage | Seeds inclusive | Minimum | Mean pieces | CPU seconds | Finishes ≤180 | Equal-CPU starts | Equal-CPU finishes ≤180 |
|---|---|---|---|---|---|---|---|
| First 64 | 10413000–10413063 | 181 / 178 | 197.703 / 197.344 | 821.774 / 792.892 | 0 / 1 | 61 / 64 | 0 / 1 |
| Independent 128 | 10413064–10413191 | 180 / 180 | 197.039 / 196.695 | 1659.382 / 1606.199 | 2 / 1 | 123 / 128 | 2 / 1 |

Across both stages, each arm recorded two finishes at or below 180 and zero at or below 175. The S113 record is a single-game result. The frozen baseline remains the reference. The per-game ledger contains all 384 results, including timings and generated nodes. At closeout, all 384 saved trace and timing hashes were checked against the corresponding receipts and checkpoint. The release includes the five input streams listed above. [Ledger](evidence/s113-games.csv) · [First-stage totals](evidence/s113-stage-0.json) · [Independent totals](evidence/s113-stage-1.json) · [Original protocol](evidence/S113_PROTOCOL.md)

## Rules and decision policy

The simulator starts a fresh seven-bag, uses SRS, Hold, five previews, and replenishes visible garbage under the 3–9 rule until all 100 rows have been supplied. Consecutive generated garbage holes differ. Each policy determines its own refill timing through its actual clears. The simulator takes the seed to deal shapes and holes. The planner receives the public board, current shape, Hold, preview and a bag mask reconstructed from shapes already revealed.

S113 changes search while retaining the robust evaluation weights. When Hold is occupied and the two unrevealed shapes left in the current bag are known as an unordered pair, S113 searches for a placement sequence feasible in either order. Hold can release the reserved piece on step seven, and the step-eight Hold input can depend on the order once revealed. This can extend a common plan to nine placements. Only its first move is played before replanning. The original audits checked both possible orders at 5,339 triggers, including 4,919 full nine-placement plans, with separate actual-game playback. [Patch](provenance/s113-orders.patch) · [First-stage audit](evidence/s113-orders-stage-0.json) · [Independent audit](evidence/s113-orders-stage-1.json)

## Exact source, weights and build

The selected source is in `policies/s113`, Git tree `5db67782c16c9bd1197a410085ecfa1766bdbd86`. It was restored from the S53 measured source archive (SHA-256 `b8b071a9bf6637c501bac66156dbf96dd2bd856fd1d04c40db5081531183894c`) plus the original S113 patch (SHA-256 `5890b357d426d66f5bdc4122b7d68fa0953631b5afa820ba999263adea4d1ffc`). Only race build inputs are packaged. The manifest omits unrelated Cargo targets and the unused client workspace member has a placeholder entry point. The rebuilt race executable **matched the historical S113 executable byte for byte** on the verification host. [Per-file SHA-256 inventory](evidence/source-s113.json) · [Historical build identities](provenance/s113-build.json) · [Trial settings](provenance/s113-lock.json)

All 14 fixed evaluation coefficients are included. The original fit used seeds 3000–3159. The weights file has SHA-256 `c54f0791be54af635aeb1d3d0550e4c19716cb9f4a35a7f9790cac6e8682301c`. No external model download is needed. [Weights](policies/s113/blockfish-engine/src/ai/learned_weights.rs) · [Rules](policies/s113/support/guideline.json)

Run from the release root with Rust and Cargo 1.75.0, Python 3, and the locked Cargo dependencies. The verification build used rustc `82e1608dfa6e0b5569232559e3d385fea5a93112` on `x86_64-unknown-linux-gnu`. Add `--offline` if the crate cache is populated. Linker and toolchain differences can change an executable digest.

```sh
cargo build --release --locked --manifest-path policies/s113/Cargo.toml \
  --target-dir target/s113 -p blockfish --no-default-features \
  --features race,cheese-robust,bag-placebo --bin blockfish-race
S113=target/s113/release/blockfish-race
sha256sum "$S113"
# Expected on the original toolchain:
# f2d36083f7515ad7ac58e4182adbd249b61c76f594dda681b31a279d063be290
python3 verify.py --engine "$S113"
```

The verifier checks source and replay hashes, reconstructs the two stage summaries from the CSV and feeds the five saved input streams through native game physics. Each lock must match its recorded garbage progress, ending on the first lock that reaches 100. To play back only the selected finish:

```sh
"$S113" --replay-file replays/s113-178.json
# Verified 178 pieces, 100 garbage rows, seed 10413043
```

### Exact frozen control

The measured control is the historically archived `learned-robust` executable, built with `race,cheese-quality,robust-backup`. Its build ledger records source fingerprint `eae8565dcf9cc3fd66685412a0bd990740df9e4eb7f187c35dace11034d7ea41`. The fork already publishes that exact binary (Git blob `48253360eb2acbcce546c00388f48144eea0e8b0`), the S11 checkpoint source and the build records at commit `e40fc7f3e1960c844c2df29836263ee541af4e23`. The S11 archive SHA-256 is `3f4dd64123cf879861c510c2a34df008c691a6e1107e633e7a2b794100b17886`. Use the pinned binary for exact historical control reproduction. [Frozen binary](https://github.com/jush0147/blockfish/blob/e40fc7f3e1960c844c2df29836263ee541af4e23/research/bin/learned-robust) · [S11 source and manifest](https://github.com/jush0147/blockfish/tree/e40fc7f3e1960c844c2df29836263ee541af4e23/research/checkpoints)

```sh
REV=e40fc7f3e1960c844c2df29836263ee541af4e23
git fetch https://github.com/jush0147/blockfish.git "$REV"
mkdir -p target/frozen
FROZEN=target/frozen/learned-robust
git show "${REV}:research/bin/learned-robust" > "$FROZEN"
echo "c9516ea2d6c77029a2de192627c541002fb3f2046ab681bf1410a70f3205aa50  $FROZEN" | sha256sum -c -
chmod +x "$FROZEN"
python3 verify.py --engine "$FROZEN"
```

### Historical evaluation commands

These commands document how the archived scores were obtained. They perform a full search. Closeout used only the build and playback commands above. The S113 batch used 32,000 generated nodes per lock and a 42 CPU-second process cap for each arm. S107 used 24,000 and 35 CPU seconds. Both used the original cost factors `5,10,10,10` and no move deadline.

```sh
prlimit --cpu=42:42 -- "$S113" 100 -q -s 10413043 -G 3 -g 9 \
  -A 32/5,10,10,10 --trace-file target/reproduced-s113-178.json
prlimit --cpu=42:42 -- "$FROZEN" 100 -q -s 10413043 -G 3 -g 9 \
  -A 32/5,10,10,10 --trace-file target/reproduced-frozen-197.json
prlimit --cpu=35:35 -- "$FROZEN" 100 -q -s 10407058 -G 3 -g 9 \
  -A 24/5,10,10,10 --trace-file target/reproduced-frozen-176.json
```

For the independent minima, the same 32,000-node commands use seed 10413129 for S113 and 10413121 for the control. Wall time and per-step timing fields are machine dependent. The closeout used existing games, original policy hashes and project-generated native traces. [License](LICENSE.txt)
