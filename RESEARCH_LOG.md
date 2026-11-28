# Blockfish 100L Cheese Race Research Log

**Branch**: `rescue/independent-validation-20261116`  
**Objective**: Achieve **≤ 161 pieces** on official Jstris 100L Cheese Race (`block-stacker` `Ruleset::guideline()`, `previews = 5`, `total_lines = 100`, `min_height = 4`, `max_height = 9`, `BagTracker` only, zero peeking) — beating the 162-piece world record.

---

## 1. Exact Mathematical Laws & Constraints

1. **Zero Multi-Garbage Clears (`ds ∈ {0, 1}` Always)**:
   - Every intact garbage row has 9 filled cells and 1 empty hole, and consecutive garbage rows never share the same hole column (`offset ∈ 1..=9`).
   - Therefore, the set of empty cells across all garbage rows `0..g` has connected components of size **1**. No connected 4-cell tetromino can simultaneously occupy holes in 2 different garbage rows.
   - **Piece-count identity**:
     $$P = 100 + Z$$
     where $Z$ is the number of `0ds` moves (`ds == 0`).
   - **Cell conservation**:
     $$4P = 100 + 10K + R \implies P = 25 + 2.5K + \frac{R}{4}, \qquad Z = 2.5K + \frac{R}{4} - 75$$
     where $K$ is non-garbage lines cleared (`nds`) and $R$ is remaining stack cells at finish.
   - **Target Budget for $P \le 161$**:
     - Requires **$Z \le 61$** `0ds` moves and **$K \le 53.4$** `nds` lines (assuming $R \approx 10$).
     - **`O`-piece lower bound**: `O` (`2x2`) can never clear a 1-wide garbage row (`ds = 0` always). Across ~161 pieces, ~22–23 `O` pieces appear, forcing ~22–23 `0ds` moves alone.
     - Therefore, **non-`O` `0ds` moves must be reduced to ≤ 38–39** (from ~74 in current legal baseline and ~42.5 in `WG_ds_init` `164.60`).

2. **Exact Deterministic Windows Under Legal Observability**:
   - Under `min_height = 4, max_height = 9`:
     - On any clear (`lines > 0`), new garbage spawns only if `g_after < 4` (`num = max(0, 4 - g_after)`). Thus whenever `g >= 5`, clearing `g -> g-1` (`ds=1`) is **100% deterministic (0 spawned rows)**! Starting from `g = 9`, clearing `9 -> 8 -> 7 -> 6 -> 5 -> 4` has zero unknown hole randomness for 5 consecutive moves.
     - On a non-clear (`lines == 0`), `target_g = 9`, so `9 - g` unknown garbage rows immediately spawn if `g < 9` (unless `g == 9` or `rem_g == g`).
   - **7th-piece determinism**: On ~1/7 of turns (`bag_mask.count_ones() == 1`), `BagTracker` deterministically knows the 7th piece after `(hold, cur, next5)`. When `bag_mask.count_ones() == 2`, there are only 2 possible orderings for the next 2 pieces.

---

## 2. Verified Baseline Benchmarks

### 2.1 `ex_distill -- eval_h2_stk` (Seeds `101..=105`, prior verified run)
- `LEGAL_h2stk03_p5_b120`: `mean=196.60 min=190 max=205 top=0 nds=67.60 dt=30.91s`
- `LEGAL_h2stk03_nog0_p5`: `mean=195.40 min=190 max=200 top=0 nds=67.00 dt=19.85s`
- `ORACLE_p20_EXCH_b240` (non-legal upper bound): `mean=176.40 [175, 183, 165, 176, 183] nds=59.40 cov_nxt=12.6%`

### 2.2 `bench_legal -- baseline` (Legal 5-seed ablation `101..=105`)
- `r3_gbox_p5_b120`: `mean=199.20 [188..209] nds=68.00 0ds=99.20 (cov=35.0 O=20.2 nar=8.2 wide=31.8 g0=0.0 end=4.0) cov_nxt=17.6% avg_c=12.4 | 18.9s`
- `r4_gbox_p5_b120`: `mean=197.00 [191..204] nds=67.80 0ds=97.00 (cov=32.8 O=21.0 nar=8.2 wide=31.2 g0=0.0 end=3.8) cov_nxt=18.6% avg_c=11.7 | 31.8s`
- `h2stk03_p5_b120`: `mean=196.60 [190..205] nds=67.60 0ds=96.60 (cov=33.8 O=23.2 nar=8.4 wide=25.6 g0=0.0 end=5.6) cov_nxt=18.0% avg_c=11.7 | 24.4s`
- `h2stk03_nog0_b120`: `mean=195.40 [190..200] nds=67.00 0ds=95.40 (cov=33.0 O=21.4 nar=8.2 wide=26.2 g0=0.0 end=6.6) cov_nxt=18.2% avg_c=12.3 | 18.6s`
- `h2stk03_nog0_b480`: `mean=196.80 [192..204] nds=67.60 0ds=96.80 (cov=31.2 O=24.8 nar=6.0 wide=30.8 g0=0.0 end=4.0) cov_nxt=16.2% avg_c=12.5 | 115.2s`
  - **Key insight**: Scaling beam width 4x (`120 -> 480`) did NOT improve legal score (195.40 -> 196.80).

---

## 3. Root-Cause Diagnosis

1. **Evaluator Pathology (`models/crn_r3_h2stk03.txt`)**:
   - Model is **purely linear** (`mlp_weight = 0.0`) with many key features at **zero weight** (`h2_blocks`, `h4_blocks`, `near_full_9`, `near_full_8`, `h1_ds_clears_rg_open_h2`, `clean_skim_rows`).
   - `rem_g` weight is **`+2.1189`** per row while covering `h1` (`h1_blocks=+0.026`, `h1_open=-0.255`, `pe_net=+0.228`, etc.) totals only `~1.05–1.50` pieces! Thus clearing `h1` by covering `h2` (`ds_cov_next`) scores **better** than skimming/setting up cleanly (`cov_nxt=18.2%` legal, `12.6%` even in 20-preview Oracle).
   - `stack_cells` weight (`+0.030`) massively underprices stack mass (true conservation cost is up to `0.25` pieces/cell when not aligned with garbage clears), and `stack_cells_above1` is zero.
2. **Beam Search Physics & Lookahead Mismatch (`beam.rs`)**:
   - Main beam defaults to `simulate_cheese_spawn = false`, letting `g` hallucinate `4 -> 3 -> 2 -> 1 -> 0` (corrupting `h2/h3/h4` and triggering `g=0` features) and missing `0ds` height jumps back to `g = 9`.
   - `target_depth` stops at `total_known - 1` even when `bag_mask.count_ones() == 1` (deterministic 7th piece).
   - Endgame (`rem_g <= 9`, 100% deterministic known board) lacks a dedicated exact/deep solver (`end = 6.6` `0ds` moves still wasted).

### 3.3 Oracle Ceiling Ablation (`crn_r3_h2stk03` Plateau at ~176 Pieces)
Verified runs on seeds `101..=102` with exact `zds_o` (`placed_c == 'O'`) metric:
- `OR_p14_b160_h2nog0`: `mean=184.00 [187, 181]` (`0ds=84.00`, `cov=28.5 O=18.0 nar=8.5 wide=26.0 end=3.0`, `cov_nxt=17.5%`)
- `OR_p14_b240_h2nog0`: `mean=178.50 [179, 178]` (`cov=29.0 O=15.0 nar=5.0 wide=26.5`, `cov_nxt=15.0%`)
- `OR_p20_b240_h2nog0` (`trace101`): seed 101 = `175`
- `OR_p20_b500_h2nog0`: `mean=176.00 [175, 177]` (`nds=59.50 0ds=76.00`, `cov=23.5 O=16.0 nar=12.0 wide=22.0 end=2.5`, `cov_nxt=12.5%`, `avg_c=12.2`)
- `OR_p30_b240_mpr40`: `mean=177.50 [177, 178]` (`cov=31.0 O=17.5 nar=5.5 wide=20.5`, `cov_nxt=15.0%`, `avg_c=11.4`)
- Weight probes on `OR_p14_b240`: `rg=1.70` (`186.00`), `rg=2.60` (`180.50`), `rg=3.20` (`186.00`), `clean160` (`202.50`), `clean145` (`205.50`), `stratify_rem_g` (`191.00`), `prog_mpr` (`183.50`) — all worse than baseline `178.50`.
- **Actions Run #2 (`spatial_r1` / `spatial_r2`) postmortem**: `OR_p6=242.40` because `train_spatial.rs` trained ~97% on pairwise ranking imitating weak depth-6/12 beam preferences (`val_w=0.03`) and `B=8` rollouts using heuristic `clean_physics_cost(..., 1.88)` instead of true multi-move piece-to-finish outcomes.
- **Implication**: Breaking `<= 166` legally requires breaking the **Oracle ceiling down to <= 158–160** (cutting non-`O` `0ds` from `~60` down to `<= 42–44`). Simply widening/deepening beam with `m_h2_nog0` plateaus at `~176` because intermediate linear beam pruning (`d=2..10`) rejects temporary clean setups that save 2–4 pieces over the next 6–15 placements.

### 3.4 Whole-Game DS-Bucketed Oracle (`164.60 [160..170]`) & Round WG-1 Postmortem
- **Cell-Conservation Whole-Game DS-Bucketed Search (`diag_cheese -- wg_break`)**:
  - `WG_ds_init` (`ew_cons22` with `taper_rem=5`, `B=3000`, `strat_np=true`, seeds `101..=105`): **`mean=164.60 [160..170]`** (`per_seed=[163, 163, 160, 167, 170]`, `nds=54.80`, `0ds=64.60 (cov=19.2 O=17.8 nar=3.8 wide=22.0 end=1.8)`, `cov_nxt=13.2%`, `r_end=10.4`). Seed `103` hit **`160`**.
- **Round WG-1 (`models/spatial_wg1.txt`, GitHub Actions Run #6)**:
  - Spatial MLP improved `+41.4` pieces over its own linear skip (`OR_p6_b120_sp_lin = 247.20 -> OR_p6_b120_sp_full = 205.80`) and beat its `cons:crn_r3` teacher at `OR_p12` (`186.40/188.00` vs `192.00`).
  - Legal `p=5` (`bench_legal spatial5_q models/spatial_wg1.txt`): `sp_rpimc_w8_h9 = 191.80 [183..202]` (`cov=33.0`, `wide=29.4`, `end=4.0`).
  - **Root Causes of `+27.2` Gap (`191.80` vs `164.60`)**:
    1. Ridge regularization toward `0` collapsed `stk_cells = +0.000`, leaving linear skip dysfunctional (`OR_p6_sp_lin = 247.20`).
    2. Off-policy Oracle-only rollouts (`--roll-horizon 22`, no `--wg-ds`, `--cal-v-weight 0.0`) + overfitting after epoch 5 (`ep=5: 2.973 -> ep=30: 3.136`).
    3. `beam.rs` exact endgame only covered `rem_g0 <= 7` (`8..=9` already 100% deterministic!), `endgame_rollout_crn` used narrow `48/32` width, and `root_pimc_eval_world` checked only 4 spatial leaves.

- **Round WG-3 (`models/spatial_wg3.txt`, GitHub Actions Run #8) & Diagnostic Decomposition**:
  - `OR_p6_sp_lin = 210.00`, `OR_p6_sp_full = 203.40`, `OR_p12_best = 188.20`, `LEGAL_rpimc_flat_best = 194.60 [187..203]`, `sp_rpimc_sim_w8_h9 = 195.60 [192..200]`.
  - `diag_cheese` decomposition (`101..=102`): `WG_ds_b32_c22 = 196.00`, `WG_ds_b200_c22 = 177.50`, `OR_p30_ds16_b160_c22 = 178.00`.
  - `bench_legal fast2 models/spatial_wg3.txt ds3` (`101..=102`): `2_ew4_ds3_w6_b16 = 215.50 [210, 221]`, while `3_cons22_ds3_w6_b16 = 320.00` (1 topout, `cov=175`).
  - **Key Root Causes**:
    1. **Finite-horizon conservation pathology**: At finite horizon (`rem_g > 5`), `stack_cell = -22` with `nds_pen = 0` rewards hoarding cells upward (`cov=175` -> topout in flat/short beam), and `endgame_cell_taper` in [`fast_eval.rs`](file:///home/antigravity/jush0147/blockfish/blockfish-engine/src/ai/fast_eval.rs#L709-L715) ignores excess cells `stack_cells > rem_garbage` (which strictly cost `+0.25` pieces/cell).
    2. **MLP `±2.5` clamp & Phase 3 teacher destruction**: `mlp / (1.0 + mlp.abs() / 2.5)` in [`spatial_val.rs`](file:///home/antigravity/jush0147/blockfish/blockfish-engine/src/ai/spatial_val.rs#L898) caps nonlinear corrections at `[-2.5, +2.5]` pieces, while [`train_spatial.rs`](file:///home/antigravity/jush0147/blockfish/blockfish-engine/examples/train_spatial.rs#L3084-L3265) Phase 3 rollouts (`bw=24`) flipped **1,212** `WG_ds` winning pairs (`flip=62.1%`) and Ridge collapsed structural weights to bounds (`stk_cells` & `h1_blk`/`cov_holes` pinned to `lb`, `OR_p6_sp_lin = 210.00`).
    3. **Oracle `WG_ds` (`164.60`) still leaves ~8–10 `0ds` moves on the table**: `wide=22.0, cov=19.2, r_end=10.4` (`expand_cap` capped at `1500` in [`diag_cheese.rs`](file:///home/antigravity/jush0147/blockfish/blockfish-engine/examples/diag_cheese.rs#L3217)).

### 3.5 Rounds WG-4, WG-5 & Bottleneck Pivot to Direct Legal Policy Optimization
- **Round WG-4 (`models/spatial_wg4.txt`, Actions Run #11)**:
  - Unflipped CRN + `mlp_sat=±12.0` caused severe MLP cell-hoarding (`OR_p6_sp_full = 400.00`, 5/5 top-out; `LEGAL sp_rpimc_sim_w8_h9 = 204.40`).
- **Round WG-5 (`models/spatial_wg5.txt`, `models/spatial_wg5_ep0.txt`, Actions Run #12)**:
  - Gated MLP raw height/cells (`sparse 20..80`, `dense j==0, 3..=22`), tightened `mlp_sat` to `±5.0`, added `evaluate_linear_board_with_bag_no_pe` (`spatial_no_pe_internal`), relaxed collinear bounds, allowed CRN flip `< -0.55` (`crn_flipped=781`).
  - **Linear backbone & `no_pe` speedup succeeded**: `OR_p6_sp_lin` dropped `244.40 -> 204.40` (0 top-out); `sp_rpimc_linfast_nope_w8_h9` matched `sp_rpimc_sim_w8_h9` at `198.20` while running **2.67× faster** (`149.8s` vs `400.1s`).
  - **Remaining structural bottlenecks**:
    1. **MLP still hoards via 2D occupancy bits (`sparse 0..20`, `120..160`)**: `OR_p6_sp_full = 323.80` (3/5 top-out), `LEGAL_rpimc_flat_ep0 (194.80)` beat `best (201.00)`.
    2. **Ridge attenuation bias**: `h1_cc + h1_blk + cov_holes + blk_over_h = +0.89 < rem_g (+1.62)`, causing greedy `h2`-covering downstacks (`cov_nxt = 18–20%`, `cov = 33–36`).
    3. **Bounded cell-conservation (`cons_cap`) & Deep Determinized DS-PIMC (`deep_ds_pimc`) negative results**:
       - `cap14/cap18` (`stack_cell=-22` up to cap) still degraded Legal `ds3` (`266.50 / 310.00`).
       - `deep_c22_ds8_w8_b24` (DS-bucketed `ds_target=8` with `strat_np` + `ew_cons22` internal + `wg5_ep0` leaf) got `208.00` (0 top-out, `nar=7.5`, but `cov_nxt=20%`) — proving **Strategy Fusion** when determinizing 10+ unknown pieces in PIMC (`h=5: 195.4` → `h=8: 191.8` → `ds=8 (h≈15): 208.0`).
- **Pivot — Direct Legal `p=5` Optimization (`examples/opt_legal.rs`)**:
  - Instead of indirect supervised regression to noisy/confounded Oracle rollouts, directly optimize the pure-linear `SpatialValueModel` (99 params, `rem_g` anchored for piece-unit calibration) on **actual Legal `p=5` gameplay** via Antithetic Evolution Strategies + Adam + CRN (`spatial_no_pe_internal`, ~3s/eval on 4 cores), then stack flat `h=8` PIMC (`-15` to `-19` pcs lift) and non-clairvoyant rollouts on top.

- **Round BC-1 (`models/spatial_bc1_lin.txt`, `models/spatial_bc1.txt`, Actions Run #15 — NEW ALL-TIME LEGAL RECORD)**:
  - **Full-Action-Space Afterstate Cross-Entropy BC** (`examples/train_bc.rs`) on 120 `WG_ds B=1400` games (`167.21` mean, `19,945` decisions, `918,229` legal moves, `needs_pe = false`, ZERO Phase-3 rollouts):
    - `val_ce = 0.9158` (LIN, `top1=71.1%`, `top3=92.5%`, `rem_g=1.683`) / `0.8946` (MLP, `top1=71.3%`, `top3=92.7%`).
    - **`LEGAL_pimc_w8_bc_lin`: `188.80 [183..196]`** (0 top-out, `126.5s`) — **breaks 190-piece barrier**, beating previous all-time record `spatial_wg1` (`191.80`) by `-3.0` pcs and WG-5 (`198.20`) by **`-9.4` pcs**!
    - `sp_rpimc_linfast_nope_w8_h9` (`bc1_lin`): **`189.20 [182..195]`** (`cov=26.4`, `147.3s`).
    - `lin_nope_pre3_w12_h11_b28` (`bc1_lin`): **`189.00 [183..203]`** (`wide=23.8`, 4/5 seeds `<= 190`, but `cov` rose to `33.4` due to `h=11` Strategy Fusion).
    - **`LEGAL_pimc_w8_bc_mlp`: `191.60 [188..195]`** (0 top-out — completely eliminated WG-4/WG-5 MLP cell-hoarding!).
  - **Round BC-2 (`models/spatial_bc2_lin.txt`, `models/spatial_bc2.txt`, Actions Run #16 — NEW ALL-TIME LEGAL RECORD `186.00`)**:
    - 120 clean `WG_ds` + 40 Legal BC-DAgger games (`3,476` recovery decisions, `1,079,664` legal moves, `wd_mlp=0.015`):
    - **BC-DAgger cured MLP off-policy overfitting**: on plain `p=5` beam (`LEGAL_b120`), **`bc2_mlp` (`198.20 [191..203]`) beat `bc2_lin` (`201.20`) by `-3.0` pcs** (first time plain `p=5` beam broke `< 200`!), and `sp_rpimc_sim_w8_h9` improved from `192.20` (`bc1_mlp`) → `188.75` (4/5 seeds before 90m cutoff).
    - **CVaR Anti-Strategy-Fusion breakthrough (`bc_cvar` on `bc2_lin`)**:
      - `bc_h8_w16_b32` (no CVaR): `191.20` (`cov=33.2`, `cov_nxt=20.0%`)
      - `bc_h8_w16_b32_cvar25`: **`186.60 [177..192]`** (**`-4.6` pcs**, `cov=29.0`, `end=3.4`, **seed 103 hit `177`!**)
      - **`bc_h9_w16_b32_cvar30`**: **`186.00 [182..195]`** (**`-5.2` pcs**, `nds=63.20`, `nar=7.4`, `wide=26.2`, `cov_nxt=16.4%`, 3/5 seeds `<= 183`!)
  - **Round NC-1 (Actions Run #17) & BC-2 `spatial_probe`**:
    - `spatial_probe`: **`bc2` full MLP hit `OR_p6 = 199.40 [195..208]`** (first time `OR_p6 < 200`, `mlp = -0.01..-0.46`, zero hoarding!), beating `bc2_lin` (`200.00`) and `h2nog0` (`204.20`).
    - Non-Clairvoyant 1-ply rollout (`nc_h5_nc10 = 245.60`, `nc_h6_nc12 = 250.60`, `mlp_h6_nc12 = 254.00`): negative result — 1-ply greedy rollout is too weak and adds noise (`avg_c = 15.9`), confirming `b=32` in-world beam + CVaR (`186.00`) is strictly superior.
    - `bc2` MLP + CVaR: `mlp_h9_w16_b32_cvar40 = 188.20 [180..196]`, `cvar30 = 188.40` (`nar=5.6`).
  - **Round ES-3 & CVaR-Pro (`models/spatial_es3.txt`, Actions Run `45086995056` — NEW ALL-TIME LEGAL RECORD `185.80`)**:
    - **CVaR-Pro on `models/spatial_bc2_lin.txt`**:
      - **`pro_h9_w20_b36_cvar35`**: **`185.80 [182..193]`** (`[183, 193, 186, 185, 182]`, current all-time Legal `p=5` record!).
      - `pro_h10_w20_b40_cvar40`: regressed to `189.40` (`cov=40.0`), confirming `h=9` is the Strategy Fusion boundary.
    - **Fixed Direct Legal ES-3 (`opt_legal.rs`, unclamped `dense[3..=22]`, `b=64`, NO PIMC)**:
      - Improved training `b=64` from `200.62 -> 196.22`, but held-out `101..=105` `cvar_top2` (Run #20 `45097331474`) regressed slightly vs `bc2_lin` (`plain_p5_b120=202.40`, `h9_w16_b32_cvar30=187.20`, `h9_w20_b36_cvar35=187.80`) due to small-sample `b=64` overfitting.
  - **Round BC-3 (`SPATIAL_VAL_V4`, `models/spatial_bc3_lin.txt` & `models/spatial_bc3.txt`, Actions Run #21 `45098011902` — NEW ALL-TIME LEGAL RECORD `183.60`)**:
    - Upgraded `SpatialValueModel` to `SPATIAL_VAL_V4` (`SPARSE_DIM: 186 -> 330`, `DENSE_DIM: 74 -> 82`, 100% V1/V2/V3 backward-compatible): added adjacent column height diffs `dh[0..9]` (`63` bits), exact `h1`/`h2` 3-col contour (`32` bits), nonlinear `h1/h2/h3/holes` cover buckets (`16` bits), `row_g` skim-to-uncover-h1 & hand tactical interactions (`30` bits), and 8 dense scalars.
    - Trained on `150` `WG_ds (B=1600)` + `50` Legal DAgger games (`29,352` decisions, `1,356,107` legal moves, `needs_pe=false`):
      - **`plain_p5_b120` (ZERO PIMC)**: dropped **`-7.80` pcs** (`201.20 -> 193.40 [190..197]`)!
      - **`pro_h9_w16_b32_cvar30`**: **`183.60 [173..189]`** (**NEW ALL-TIME LEGAL RECORD**, `-2.20` pcs over `185.80`; `cov` dropped `32.2 -> 27.0`, `cov_nxt` `16.4% -> 14.8%`, **seed 103 hit `173` legally!**).
      - **`pro_h9_w20_b36_cvar35`** (4/5 seeds before 90m cutoff): `101:179, 102:188, 103:177, 104:185` (**4-seed mean = `182.25`**!).
    - Remaining gap (`183.60` vs `WG_ds 164.60`): `cov=27.0 (+7.8)`, `nar=8.6 (+4.8)`, `wide=24.8 (+2.8)`, `end=6.0 (+4.2)`, `O=17.2 (-0.6)`.
  - **Round BC-4 (`SPATIAL_VAL_V5` + Spatial-guided Endgame, `models/spatial_bc4_lin.txt` & `models/spatial_bc4.txt`, Actions Run `45116823389` — NEW ALL-TIME LEGAL RECORD `183.40`)**:
    - Upgraded to `SPATIAL_VAL_V5` (`374` sparse / `90` dense: exact `h1_clean_fit` without covering `h2`, 5-col outer contour around `h1`/`h2`, garbage height regime bits) + wired `SpatialValueModel` into `solve_endgame_ds` / `endgame_world_ds`.
    - Trained on `150` `WG_ds (B=1800)` + `60` Legal DAgger games from `spatial_bc3_lin.txt` (`30,063` decisions, `1,389,534` legal moves): `val_ce = 0.9773` (LIN, `top1=70.4%`) / `0.9662` (MLP, `top1=70.7%`, `top3=92.0%`).
    - **`LEGAL_pimc_w8_bc_lin` (`w=8, h=8, b=24, roots=8`, 149.6s)**: **`183.40 [179..190]`** (**NEW ALL-TIME LEGAL RECORD**, `[179, 183, 182, 183, 190]` — **`-5.80` pcs** faster/stronger than BC-3's `w8 = 189.20` and 5× faster than `h9_w16`!).
    - `LEGAL_b120_bc_mlp`: **`194.80 [191..203]`** (4/5 seeds `<= 194` with ZERO PIMC!); `end` in `pro_h9_w16_b32_cvar30` dropped `6.0 -> 4.2` (`-1.8` pcs saved in endgame).
    - **`v5_search_break` (Actions Run `45124242227`) & `OR_p20` Diagnostic (`spatial_bc4_lin.txt`)**:
      - `h8_w16_b28_r12_cvar25`: `185.00 [181..190]`; `ds5_w16_b24_r12_cvar30`: `187.40`; `bc4` MLP `cvar16`: `186.00` (seed 103 = **`173`**, seed 101 `cov=19`).
      - **Key Root-Cause Discovery (`diag_cheese spatial_or_p20 models/spatial_bc4_lin.txt`)**: Even with **20 previews + 100% exact holes + `b=240`**, `spatial_bc4_lin.txt` only hits **`176.00 [175, 177]`** (`nds=59.50`, vs `WG_ds` `163.00`, `nds=54.80`).
      - **`nds_expectimax` (Actions Run `45134409140`)**: Proved `nds_pen > 0` in finite-horizon beam is mathematically equivalent to rewarding `stack_cells` (`C_d = C_0 + 4d - ds - 10*nds`) and degrades Legal play (`avg_c: 12.2 -> 20.3`, `w8_h8: 183.40 -> 186.40 -> 208.00`). Exact 7-bag 1-ply Expectimax (`nc_exp_rh0`) improved `plain_b120` by `-4.0` pcs (`199.20 -> 195.20`) but trailed `w8_h8` (`183.40`).
      - **`full_mlp_pimc` (Actions Run `45144768300` — NEW ALL-TIME LEGAL RECORD `181.20 [175..187]`!!)**:
        - Running **Full V5 MLP (`models/spatial_bc4.txt`) INSIDE the PIMC inner beam (`spatial_rerank_only = false`)** broke the 183-piece barrier with a clean monotonic scaling curve:
          - `fullmlp_w8_h8_b24_cvar0`: `187.80` (`182.6s`)
          - `fullmlp_w12_h8_b24_cvar25`: `184.60` (`279.1s`, `-3.20` pcs)
          - **`fullmlp_w16_h8_b28_cvar25`**: **`181.20 [175..187]`** (`[101:187, 102:184, 103:180, 104:180, 105:175]`, `nds=61.40`, `wide=22.8`, `O=17.6`, `nar=6.8`, `end=4.2`, `459.1s` — **3/5 seeds `<= 180`**, `-3.80` pcs better than `bc4_lin` on the exact same config `185.00`, AND faster!).
      - **Round BC-5 (`128x48` V5 NNUE + Dropout `0.15` + LS `0.02`, `models/spatial_bc5.txt` & `models/spatial_bc5_lin.txt`, Actions Run `45152685776`)**:
        - Trained on `350` `WG_ds (B=900, mean=168.61)` + `50` DAgger (`spatial_bc4.txt`) games (`63,011` decisions, `2,907,240` legal moves): achieved all-time best `val_ce = 0.8974` (`top1=71.8%`, `top3=92.3%`, `-0.0688` CE better than BC-4!), `LEGAL_pimc_w8_bc_mlp = 186.20` (beat `bc5_lin 188.20`), but 4-seed `fullmlp_w16` averaged `187.00` (`101:183, 102:185, 103:189, 104:191`) — weaker `B=900` teacher (`+1.88` pcs worse than BC-4's `B=1800`) + lower DAgger ratio (`12.5%` vs `28.6%`).
      - **`fullmlp_scale` & 10-Seed (`101..=110`) Strict Baseline (Actions Run `45170400970`)**:
        - `spatial_bc4.txt` (`fullmlp_w16_h8_b28_cvar25`) on 10 seeds (`101..=110`): **`mean = 187.90 [175..201]`** (`101..=105: 181.20`, `106..=110: 194.60`, `cov=30.7`, `cov_nxt=17.9%`, `seed 108 cov_nxt=27%`). Scaling to `w20/w24` and `h9` stayed flat (`187.00–187.40`), confirming that Oracle-`WG_ds` 1-ply BC + PIMC scaling has plateaued at `~187` (10-seed).
      - **Round ExIt-1 (`examples/train_exit.rs`, `models/spatial_exit1.txt`, Actions Run `45203324414`, 43m)**:
        - `64` Legal CVaR-25 self-play games (`mean = 187.84`, `11,866` decisions) distilled soft Q-values + true Legal MC returns: `val_soft_ce` `1.4979 -> 1.3931`, `legal_v_mae` `10.89 -> 4.98`, `rem_g = 1.718`.
        - Held-out 10-seed (`101..=110`) `fullmlp_w16`: **`189.30 [180..200]`** (improved hard seeds `106..=110` from `194.60 -> 190.40` (`-4.20` pcs, `cov_nxt` `17.9% -> 17.0%`), but regressed on `101..=105`, staying on the ~188 plateau).
      - **Round BC-6 (`SPATIAL_VAL_V6` Exact 2D `3×3` Pattern NNUE `64x32`, `models/spatial_bc6.txt` & `models/spatial_bc6_lin.txt`, Actions Run `45238581076`, 54m)**:
        - Improved `val_ce` to `0.9529` (LIN) / `0.9443` (MLP, `top1=71.3%`) on the exact same BC-4 dataset (`150 WG_ds B=1800 + 60 DAgger`), `LEGAL_b120_bc_lin = 196.60`, `LEGAL_pimc_w8 = 185.80` (`104:177`), and `10-seed` `fullmlp_w16 = 190.00 [186..198]` (beat `bc4` on seeds `108` `-10` pcs and `109` `-15` pcs, confirming ~188–190 is the structural ceiling of `h=8` clairvoyant `root_pimc`).
      - **`leaf_pimc_break` (Actions Run `45252557365`, 16m, 10 seeds `101..=110`)**:
        - Non-Clairvoyant Prefix-6 + CVaR Leaf-PIMC (`lpimc_h10=196.00`, `h11=195.70`, `h12=194.00`) trailed `root_pimc` (`187.90`) by `+6.1` pcs because Stage-1 opaque `0x3FF` spawns poison the depth-1..5 beam (`cov` jumped `30.7 -> 36.9`, `cov_nxt` `17.9% -> 19.9%`).
      - **`risk_calib` (Actions Run `45284574903`, 1h06m) — CRITICAL BENCHMARK BUG DISCOVERED!!**:
        - `rc_mlp_150` produced **BIT-FOR-BIT IDENTICAL** scores (`187.90`) to baseline, exposing a silent bug in `bench_legal.rs` `wg5_lin_sweep` (lines 698–699): it had zeroed `sm_val.b3 = 0.0; sm_val.w3 = [0.0; ...]` on load, meaning EVERY prior `full_mlp_pimc` / `fullmlp_w16` / `fullmlp_scale` / `leaf_pimc_break` / `risk_calib` run on `bc4`, `bc5`, `bc6`, and `exit1` had been running **PURE LINEAR SKIP ONLY (`has_mlp=false`)**!
      - **REAL FULL-MLP 10-Seed (`101..=110`) Showdown (Actions Run `45295407061` — NEW ALL-TIME 10-SEED LEGAL RECORD `185.60 [176..193]`!!)**:
        - **`models/spatial_bc4.txt` (`V5 64x32` REAL FULL MLP, `has_mlp=true`)**: **`185.60 [176..193]`** (`[101:180, 102:184, 103:176, 104:188, 105:193, 106:187, 107:185, 108:186, 109:185, 110:192]`, `nds=63.10`, `cov=28.9`, **`end=3.4`**, `2030.7s`) — **`-2.30` pcs better** than linear skip (`187.90`), worst seed dropped `201 -> 193`, hard seeds `106..=110` dropped **`194.60 -> 187.00` (`-7.60` pcs!!)**!
        - **`models/spatial_bc6.txt` (`V6 2D 3×3 Pattern 64x32` REAL FULL MLP)**: **`186.70 [182..195]`** (`-3.30` pcs better than linear skip `190.00`!).
        - **`models/spatial_bc5.txt` (`V5 128x48`, `B=900` weaker teacher + `12.5%` DAgger, Actions Run `45307436422`, 51m)**: `188.90 [181..197]` — proving teacher strength (`B=1800` `166.73` vs `B=900` `168.61`) and high DAgger ratio (`28.6%`) beat raw hidden width (`-3.30` pcs faster & stronger for `bc4` `64x32`).
        - **REAL FULL-MLP Boost & Scaled Search Ablation (Actions Run `45314615547`, 59m22s, `models/spatial_bc4.txt`)**:
          - `realmlp140_w16_h8_b28_c30` (10 seeds): **`186.70 [175..192]`** (seed `103` hit **`175`**, max `192`, `cov_nxt=17.0%`, `1612.0s`) — naturally trained `1.0×` MLP (`185.60 [176..193]`) remains better calibrated than `1.40×` boost.
          - `realmlp_w20_h9_b36_c30` (5 seeds `101..=105`): **`186.80 [185..190]`** (vs `184.20` at `h=8, w=16, b=28, cvar=25`): deeper `h=9` clairvoyant world search suffers from 3-ply hallucination / strategy fusion (`cov_nxt` dropped to `14.2%`, `end=3.6`, but `wide` rose to `27.2`).
        - **Round BC-7 (`models/spatial_bc7.txt`, `V6 2D 3×3 Pattern 64x32`, Actions Run `45331301626`, 1h4m47s)**:
          - `100` clean `WG_ds (B=2800)` games (**`mean = 166.10`**, strongest teacher yet!) + `50` REAL-MLP DAgger games (`spatial_bc4.txt` `mlp=true`, `4341` recovery decisions, **`2327` with multi-move Soft-Q**) + `--mixed-spawn` (50% CRN real-hole + 50% opaque) -> `20,851` decisions, `967,107` moves.
          - Best LIN `val_ce = 0.9898`, `rem_g = 1.675`, `v_mae = 1.98`; best MLP (ep 6) `val_ce = 0.9839`, `top1 = 70.4%`, **`v_mae = 1.96`**, `needs_pe = false`.
          - **Held-out REAL FULL-MLP Verification (Actions Run `45340066535`, 58m49s)**:
            - `spatial_bc7.txt` standalone 10 seeds (`101..=110`): **`188.00 [181..193]`** (`nds=63.90`, `cov=29.6`, `wide=27.5`, `end=4.3`, `2193.3s`) — only `100` clean games on `1591` V6 sparse features caused early MLP saturation (ep 6).
            - `ens2 (bc4 V5 + bc7 V6)` 5 seeds (`101..=105`): **`184.60 [175..193]`** (`[101:180, 102:184, 103:175, 104:191, 105:193]`, **`cov=25.0`**, **`cov_nxt=15.2%`** — slashed `cov` by `-3.9` and `cov_nxt` by `-2.9%` vs `bc4` alone, while `wide=27.4` remained the #1 gap vs `WG_ds` `wide~16`!).
          - **REAL FULL-MLP `DS-Target=5` & Top-2 Ensemble Ablation (Actions Run `45348014227`, 51m36s, 5 seeds `101..=105`)**:
            - `realmlp_ds5_w16_b22_c25` (`spatial_bc4.txt`): `191.00 [182..197]` (`cov=31.6`, `wide=27.0`, `1742.0s`) — DS-target beam inside clairvoyant worlds amplifies strategy fusion over unknown future holes/pieces (`+6.8` pcs worse than `h=8`).
            - `ens2 (bc4 V5 + bc6 V6)`: **`184.40 [176..193]`** (`[101:180, 102:184, 103:176, 104:189, 105:193]`, `cov=25.0`, `cov_nxt=15.6%`) — virtually identical to `bc4` alone (`184.20`), confirming that **all 1-step clairvoyant-BC models share the same `~185` ceiling** caused by clairvoyance bias & strategy fusion.
          - **Non-Clairvoyant Rollout & ExIt-1 REAL FULL-MLP Verification (Actions Run `45369836460`, 42m34s)**:
            - `realmlp_h6_nc12_w16_b28_c25` (10 seeds `101..=110`): `236.00 [218..258]` (`1533.7s`) — 1-ply greedy rollout (`~230`-piece policy) adds massive variance that drowns root signal (abandoned).
            - `models/spatial_exit1.txt` REAL FULL MLP (5 seeds `101..=105`): `187.80 [181..192]` (`975.1s`, seed `104` hit **`181`**, `-7` pcs better than `bc4` `188`).
          - **REAL FULL-MLP Pure Mean (`cvar=0`) & Sharp Horizon (`h=8, 7, 6`) Ablation (Actions Run `45390096575`, `models/spatial_bc4.txt`, 5 seeds `101..=105`)**:
            - `realmlp_h8_w16_b28_c0`: **`184.80 [173..193]`** (`[101:183, 102:184, 103:173, 104:191, 105:193]`, `nds=62.80`, `cov=29.6`, `nar=9.4`, `wide=25.4`, **`end=2.8`**, `cov_nxt=15.8%`, `1055.6s`) — seed `103` hit **`173`** and `end=2.8` (all-time lowest endgame!), virtually tied with `cvar=25` (`184.20`).
            - `realmlp_h7_w20_b36_c0`: **`185.20 [180..189]`** (`[101:180, 102:184, 103:187, 104:186, 105:189]`, `cov=31.0`, `nar=7.4`, `wide=26.0`, `end=4.2`, `1388.4s`) — tightest max (`189`), `+0.4` pcs behind `h=8`.
            - `realmlp_h6_w20_b40_c0`: **`188.00 [183..191]`** (`cov=33.0`, `wide=27.0`, `1315.2s`) — confirms `h=8` is the true optimum of 1-ply-shared clairvoyant `root_pimc` (`h=5: 194.8 -> h=6: 188.0 -> h=7: 185.2 -> h=8: 184.2/184.8 -> h=9: 186.8`).
          - **Diagnosis of `+20.2` Gap (`184.80` vs `WG_ds 164.60`)**: `+16.0` of `+20.2` (`80%`!) is purely **`cov (+10.4)` + `nar (+5.6)`** (`O` is `-0.2`, `end` is `+1.0`, `wide` is `+3.4`).
          - **REAL FULL-MLP `OR_p20` Ceiling + CRN Prescreen + 2-Ply Non-Clairvoyant Expectimax (Actions Run `45410423499`, `models/spatial_bc4.txt`)**:
            - **`OR_p20_b240_sp_top1` (`has_mlp=true`, seeds `101..=102`)**: **`176.00 [175, 177]`** (`nds=59.00, cov=30.5, nar=5.5, wide=22.0, cov_nxt=16.0%, avg_c=12.5`) — **IDENTICAL** to linear skip `176.00`! Even with 20 previews + exact holes + `b=240`, `spatial_bc4.txt` still wastes `+13.0` pcs vs `WG_ds` (`163.00`), proving **search on `spatial_bc4` is saturated and the Evaluator itself is the #1 bottleneck**!
            - **`realmlp_pre4_r36_f12_w16_h8_c25` (5 seeds `101..=105`)**: **`183.80 [176..192]`** (**NEW ALL-TIME 5-SEED REAL FULL-MLP LEGAL RECORD**, `[101:182, 102:185, 103:176, 104:184, 105:192]`, `nds=62.40`, `cov=28.8`, `nar=7.0`, `wide=24.0`, **`cov_nxt=14.2%`** — lowest `cov_nxt` & `nds` ever, `-0.40` pcs over `184.20`).
            - **`realmlp_d2k4_w12_h8_b24_c25` (Phase 4B 2-Ply Non-Clairvoyant Expectimax, 5 seeds)**: **`184.40 [182..188]`** (`[101:183, 102:184, 103:182, 104:185, 105:188]`, `cov=27.8`, `end=3.0` — tightest max `188` ever!).
          - **Round V5-Q1 (`models/spatial_v5q1.txt`, Actions Run `45428604160`, recovered from artifact `research-outputs-42`)**:
            - Trained compact V5 `64x32` on `120` `WG_ds (B=1600, mean=166.98)` + `70` REAL-MLP DAgger (`198.47`) = `27,829` decisions (`8,354` with `ds_target=8` multi-move Soft-Q + relative Q-Advantage `adv_w=0.35`, 100% real-hole CRN spawns): `val_ce = 1.0405`, `v_mae = 2.06`, `rem_g = 1.680`.
            - **`OR_p20` (`has_mlp=true`, `101..=102`)**: `178.50 [182, 175]` — **MASSIVE `cov` BREAKTHROUGH**: `cov` plunged from **`30.5 -> 20.5` (`-10.0` `0ds` moves, matching `WG_ds`'s `19.2`!!)** and `cov_nxt` dropped `16.0% -> 14.0%`, while `wide` rose `22.0 -> 29.0` (exact complement to `spatial_bc4.txt`'s `cov=30.5, wide=22.0`!).
            - Part 3 (Legal `fullmlp_w16`) was cut off at 90m due to `clean_q` data generation taking 73m; model `models/spatial_v5q1.txt` recovered and committed.
            - **Held-out REAL FULL-MLP Legal Verification (Actions Run `45452866228`, 43m, 5 seeds `101..=105`)**:
              - `spatial_v5q1.txt` standalone (`fullmlp_w16`): **`186.20 [182..188]`** (`[101:188, 102:182, 103:187, 104:188, 105:186]`, `max=188`, `seed 105` improved `-7` pcs vs `bc4 193`, `1270.5s`).
              - `ens2 (spatial_bc4.txt + spatial_v5q1.txt)`: **`184.40 [176..193]`** (`[101:180, 102:184, 103:176, 104:189, 105:193]`, **`cov=25.0`**, `nds=62.40`, `cov_nxt=15.6%`, `1300.4s`) — **IDENTICAL** to `ens2 (bc4+bc6) = 184.40` and `ens2 (bc4+bc7) = 184.60`!
            - **Key Pivot — WIDE Cell-Conserving DS-Bucketed PIMC (Actions Run `45463827955`, `models/spatial_bc4.txt` REAL FULL MLP leaf, 5 seeds `101..=105`)**:
              - `wide_c22_ds5_w12_b80_c25`: `190.40 [185..199]` (`cov=29.8, wide=29.2, cov_nxt=17.8%, 905.6s`)
              - `wide_c22_ds5_w12_b120_c25`: `192.40 [185..202]` (`cov=32.8, wide=27.8, 1377.8s`)
              - `wide_c22_ds8_w10_b100_c25`: `191.00 [185..200]` (`cov=35.6, cov_nxt=19.2%, 1532.6s`)
              - Decisively rules out `ew_cons22` DS-bucketed PIMC inside finite-horizon clairvoyant worlds (`+6.6` to `+8.6` pcs worse than `realmlp_prescreen 183.80`).
          - **Round ExIt-2 (`models/spatial_exit2.txt`, Actions Run `45517753392`, 1h23m)**:
            - `64` Legal self-play games (`mean=188.89`, `11,930` decisions, `w=6, h=8, b=20, r=10, cvar=25`, 100% real-hole CRN spawns, `--v5-only`, `--adv-w 0.30`): `val_soft_ce` `1.4858 -> 1.3991`, `legal_v_mae` `12.71 -> 6.23`, `rem_g = 1.707`.
            - Held-out 5-seed `fullmlp_w16`: **`191.60 [186..195]`** (`cov=34.4, avg_c=13.2, 1426.8s`) — regressed `+7.4` pcs vs `bc4 (184.20)` because distilling a weaker `188.89`-piece `w=6` teacher + pushing `rem_g` up to `1.707` made the evaluator greedier.
          - **Round BC-8 (`models/spatial_bc8.txt`, Actions Run `45529620978`, 1h26m)**:
            - `220` `WG_ds (B=1800, mean=166.84)` + `80` REAL-MLP DAgger (`43,462` decisions, `2.01M` moves, pure V5 `64x32`): achieved best-ever V5 `val_ce = 0.9533` & `v_mae = 1.72`, YET held-out 5-seed `fullmlp_w16` regressed to **`188.00 [183..192]`** (`cov=29.0, wide=27.4, 955.4s`).
            - **Definitive Conclusion**: Lower 1-step `val_ce` to clairvoyant Oracle `WG_ds` (`bc5: 0.8974 -> 188.90`, `bc8: 0.9533 -> 188.00`, `bc4: 0.9662 -> 184.20/183.80`) does **NOT** improve Legal `p=5` `root_pimc` play!
          - **Pivot — Direct Legal REAL-MLP `root_pimc` End-to-End ES ([`opt_pimc.rs`](file:///home/antigravity/jush0147/blockfish/blockfish-engine/examples/opt_pimc.rs) → `models/spatial_pimc_es1.txt`, Actions Run `45541272919`)**:
            - Directly optimized 48 strategic parameters (`16` `lin_dense` + `32` `w3`) of `spatial_bc4.txt` directly on Legal `p=5` `root_pimc`:
            - **In just 1 single ES generation** (stopped at 31m time guard): fixed held-out `val8` (`6001..=6008`) dropped **`196.00 -> 195.00` (`-1.00` pcs!)**, and held-out 5-seed `fullmlp_w16` (`101..=105`) **immediately matched `bc4` at `184.20 [181..191]`** (`[101:182, 102:183, 103:181, 104:184, 105:191]`, **`cov=27.8`** vs `28.9`, `nar=7.0`, `nds=62.60`, max dropped `193 -> 191`, improving 3/5 seeds including `104: 188->184`!).
            - **Huge Signal**: Direct Legal `root_pimc` ES is the **ONLY** method after `BC-4` that immediately improved on Gen 1 without regressing!
          - **Colab Run #1 (`models/spatial_pimc_es2.txt`, 8-core Colab Auto-Polling Worker, 0.36 CU, ZERO Actions minutes)**:
            - `opt_pimc` Gen 1..3 held at `val8 = 193.12`; 10-seed (`101..=110`) `fullmlp_w16`: **`186.90 [181..194]`** (`[182, 183, 181, 184, 191, 193, 185, 190, 194, 186]`, `cov=29.4, cov_nxt=15.9%, 1373.5s` — 1.5× faster than Actions!).
          - **Colab Run #2 (`realmlp_calib` + 10-seed `realmlp_prescreen`, 8-core Colab)**:
            - **`realmlp_cov130` (5 seeds `101..=105`)**: **`184.20 [177..187]`** (`[101:187, 102:184, 103:186, 104:177, 105:187]`, `nds=62.40, nar=6.6, 632.2s`) — **all-time lowest worst-seed (`max=187`!)**, slashing `seed 104` by `-11` pcs (`188 -> 177`) and `seed 105` by `-6` pcs (`193 -> 187`)!
            - `realmlp_rg86`: `185.60 [173..195]` (`seed 103=173, seed 105=182, cov=24.2, cov_nxt=14.8%`); `realmlp_stk_low`: `187.40 [177..193]` (`cov=22.4, cov_nxt=12.8%`); `realmlp_rg92`: `188.40`.
            - `realmlp_prescreen` (10 seeds `101..=110`): `188.80 [176..200]` (`106..=110: 193.80`) — standard Stage-1 `fullmlp_w16` (`185.60 [176..193]`) remains 2× faster and `-3.20` pcs stronger on 10 seeds.
          - **Colab Run #3 (`realmlp_cov130` 10-seed + `cov/nar` fine sweep, 8-core Colab — NEW ALL-TIME 5-SEED LEGAL RECORD `183.00`!!)**:
            - **`realmlp_cov115_c25` (5 seeds `101..=105`)**: **`183.00 [177..189]`** (**NEW ALL-TIME 5-SEED REAL FULL-MLP LEGAL RECORD**, `[101:187, 102:185, 103:177, 104:177, 105:189]`, **`nds=62.00`** all-time lowest, `wide=22.8`, `nar=7.2`, `653.0s` — `-1.20` pcs over `bc4 184.20` and `-0.80` pcs faster/stronger than `prescreen 183.80`!).
            - `realmlp_cov130` (10 seeds `101..=110`): `185.90 [177..193]` (`104:177, 109:182, 110:188`); `cov130_c0` (5 seeds): `184.20 [173..191]` (`103:173`); `cov130_nar130`: `184.80`; `cov145`: `185.40`.
          - **Colab Run #4 (`realmlp_cov115` 10-seed + 40-seed Legal PB/Distribution Audit, 8-core Colab, 49m, `0.21` CU)**:
            - `realmlp_cov115_w16_h8_b28_c25` (10 seeds `101..=110`): **`186.70 [177..197]`** (`101..=105: 183.00`, `106..=110: 190.40`, `nds=63.70, 1343.0s`) — confirms original `models/spatial_bc4.txt` (`185.60 [176..193]`) remains the all-time 10-seed Legal champion.
            - `realmlp_cov115_w8_h8_b20_c25` (40 seeds `101..=140`): **`mean=190.38 [180..200]`** (`nds=64.97, cov=30.3, wide=29.9, <=166: 0, 1559.5s`) — establishes that the `64x32` handcrafted-feature MLP architecture has fully saturated at `~185` mean / `~173` single-seed PB (`OR_p20 = 176.00`).
          - **Phase 2–4 Colab Pro GPU/CPU Runs (#5–#14, `2026-11-25`–`11-26`)**:
            - **Run #5–#7 (`ResNet v1/v2`, 400 `WG_ds` games, L4 GPU)**: Achieved `val_ce = 0.7717` (`top1=75.26%`), yet `OR_p20 = 189.80` (vs `spatial_bc4` `176.00`) and Legal `p=5` `205` — confirming clairvoyant `WG_ds` BC hurts Legal play.
            - **Run #8–#11 (`Hybrid ResNet v1/v2`, L4/T4 GPU)**: Adding `WG_ds` to Legal self-play lowered mixed `val_ce` (`0.934 -> 0.852`) while monotonically worsening Legal `pimc_v2` (`193.20 -> 194.80 -> 199.00`), providing final proof that imitating clairvoyant `WG_ds` actively harms Legal `p=5`.
            - **Run #12–#14 (Pure Legal `p=5` `TD(λ)` Hybrid ResNet v1/v2, T4/L4 GPU)**: 72 strong Legal `root_pimc` games improved unbiased `val_mc_rmse` (`15.384 -> 14.877`) and `pimc_v2` linear-internal (`191.80 -> 190.00`), but full-MLP-internal `pimc_v2` regressed (`195.20 -> 199.00`) — 64–200 games is too noisy for a 367k-param ResNet, and `pimc_v2` trails `beam.rs` (`184.20`) by 8–11 pcs.
          - **Colab Run #15-CPU (`beam.rs` `opaque_pimc` + `w24_h9_b36`, 8-core CPU, 5 seeds `101..=105`)**:
            - Strict same-binary results: `fullmlp_base_w16_h8_b28 = 184.20 [176..193] (cov=25.0)` vs `opaque_d1 = 186.20 (cov=29.6)` vs `opaque_d2 = 188.60 (cov=34.6)` vs **`fullmlp_w24_h9_b36 = 186.40 [183..191] (cov=30.2)`**.
            - **Physics caveat on `opaque_d1/d2`**: `OPAQUE_GARBAGE_ROW` (`0xFBFF`) has no hole and is never materialized into a real clearable garbage row during `root_pimc_eval_world`, altering simulated physics rather than cleanly isolating Strategy Fusion.
            - **Key finding on `w24_h9_b36`**: Scaling search budget (`w=24, h=9, b=36, f=12`) worsened Legal play by `+2.20` pcs (`cov: 25.0 -> 30.2`), confirming `spatial_bc4.txt` + standard PIMC is saturated and motivating large-scale pure-Rust Legal `p=5` `TD(λ)` RL directly on `SpatialValueModel` (`train_spatial_td.rs`).
          - **Colab Run #16-CPU (`train_spatial_td.rs`, 2,500 Legal `p=5` games, 5 iters × 500g, 8-core CPU)**:
            - Fixed 60-seed greedy `beam=24` validation (`seeds 1..=60`, `top=0` on all iters): `Iter 0 BASE (spatial_bc4) = 203.10 [182..219]` → `Iter 1 = 206.37` → `Iter 2 = 206.72` → `Iter 3 = 208.43` → `Iter 4 = 212.93` → `Iter 5 = 212.25` (best checkpoint stayed `Iter 0`, `fullmlp_w16` same-binary A/B `184.20` vs `184.20`).
            - **Metric caveats**: `train_spatial_td.rs`'s `cov_turns` counts all turns where the top garbage hole is covered (not restricted to `ds == 0` like `bench_legal.rs`'s `cov`), and per-iter `val_mc_rmse` (`22.059 -> 20.139`) is evaluated on each iteration's own policy trajectory distribution rather than a fixed state set.
            - **Conclusion**: Absolute scalar `TD(λ)` regression on single-trajectory returns washes out `0.1`-piece sibling move rankings; pivoting to **100% Legal-Physics 2-Ply Shared-Prefix Expectimax** (`d2_top_k`) and/or **CRN Antithetic ES** directly on Legal `p=5` piece counts.
          - **Colab Run #17-CPU (`bench_legal d2_expectimax`, 5 seeds `101..=105`, 8-core CPU)**:
            - `fullmlp_base_w16_h8_b28 = 184.20 [176..193] (cov=25.0)` vs `d2k4_w16 = 192.00 (+7.80, cov=36.6)` vs `d2k6_cov115_w16 = 188.40 (+4.20, cov=33.6)`.
            - **Legality bug found & fixed in `beam.rs`**: `d2_prepped` generated `fp2` on `world 0` and passed it directly into `root_pimc_eval_world` for all worlds without checking collision/support against world-specific newly spawned garbage rows (`0..num_new`), invalidating Run #17's `d2` numbers. Fixed by filtering `fp2.norm_i <= num_new` in `d2_prepped` and adding `FastShape::intersects` collision + support guards in `root_pimc_eval_world`.
          - **Colab Runs #18–#19-CPU (`opt_pimc.rs` Direct Legal CRN ES → `model-spatial-es-v3`, strict same-binary `fullmlp_w16` 5 seeds `101..=105`)**:
            - `spatial_bc4.txt`: **`184.20 [176..193]`** (`[180, 184, 176, 188, 193]`, `cov=25.0, O=20.0, nar=8.6, wide=27.0, end=3.6`).
            - `spatial_es_v3.txt`: **`184.40 [179..190]`** (`[184, 179, 185, 184, 190]`, `cov=31.6, O=17.2, nar=6.4, wide=25.8, end=3.4`) — beat `bc4` on 3/5 seeds (`102:-5, 104:-4, 105:-3`), cut `O+nar+wide+end` by **`-6.4` pcs**, and tightened `max` `193 -> 190`, while losing `+6.6` on `cov` due to `dense[23/25/28]` stepping `-0.02`.
          - **Colab Run #21-CPU (`eval_core_ex` `spatial_model_2` bug fixed + verified by unit test `65/65`, strict same-binary `fullmlp_w16` 5 seeds `101..=105`)**:
            - Fixed critical `eval_core_ex` short-circuit bug that had silently bypassed `spatial_model_2` in ALL prior `allow_spatial=true` FULL-MLP `ens2` runs.
            - `fullmlp_base_bc4`: **`184.20 [176..193]`** (`[180, 184, 176, 188, 193]`, `707.5s`).
            - `fullmlp_ens50_bc4_esv3` (TRUE 50/50 FULL-MLP): `186.40 [184..191]` (`1149.4s`).
            - **`fullmlp_esv3_bc4cov115`**: **`184.20 [176..187]`** (`[187, 184, 187, 176, 187]`, `wide=24.0, O=18.0, avg_c=12.2, 671.0s`) — tied `bc4` mean while slashing `seed 104: 188->176 (-12)` and `seed 105: 193->187 (-6)` (`max=187`, tied all-time lowest worst-seed!).
          - **Colab Run #22-CPU (`true_ens_showdown`, first true diverse FULL-MLP 50/50 ensembles after `eval_core_ex` fix, 5 seeds `101..=105`, 8-core CPU)**:
            - `fullmlp_base_bc4`: **`184.20 [176..193]`** (`[180, 184, 176, 188, 193]`, `cov=25.0, cov_nxt=15.0%, 703.1s`).
            - `fullmlp_TRUE_ens50_bc4_bc6` (V5 + V6 2D `3×3`): `185.80 [181..192]` (`[181, 185, 192, 188, 183]`, `cov=26.2, cov_nxt=17.0%, 1213.2s`).
            - `fullmlp_TRUE_ens50_bc4_v5q1` (V5 + Soft-Q): `185.00 [182..187]` (`[183, 187, 186, 182, 187]`, `cov=24.6, cov_nxt=14.8%, 1144.9s`) — lowest `cov`/`cov_nxt` and tightest `[182..187]` range, confirming all `spatial_bc4`-family variants cluster in `183–186`.
          - **Colab Run #23-CPU (`bench_nc_rollout.rs`, Zero-Strategy-Fusion Nested Legal `p=5` Rollout Search, 5 seeds `101..=105`, 8-core CPU — FAST ELIMINATED)**:
            - `nc_k6_w8_h8_b10l_c25`: `200.20 [188..209]` (`cov=30.2, wide=35.4, 209.9s`); `nc_k6_w12_h8_b10l_c0`: `197.00 [190..207]` (`cov=36.2, wide=30.6, 280.9s`).
            - Fast-eliminated (`+13` to `+16` pcs behind `184.20`). Fixed `crn_rng` (removed hidden env seed dependency) and `DKey` (added `qc`) in `bench_nc_rollout.rs`.
          - **Colab Run #24-CPU (`train_grpo.rs`, 5,120 Legal `p=5` 2-Ply CRN-GRPO games → `model-spatial-grpo-v1`, 8-core CPU — FIRST PURE LEGAL RL TO BEAT `bc4` IN `fullmlp_w16`!)**:
            - 2-ply `val=60`: `59/60 (top=1) 269.73` → **`60/60 (top=0) 267.42`**; training `top` dropped `34/256 -> 4/256` (`tr_mean: 284.90 -> 277.62`).
            - Strict same-binary 5-seed `fullmlp_w16` (`101..=105`): `spatial_bc4 = 184.20 [176..193]` vs **`spatial_grpo_v1 = 183.60 [176..194] (-0.60 pcs)`** (`104: 188->181 (-7)`, `105: 193->185 (-8)`, `nds: 62.4->62.2, O: 20.0->19.0, nar: 8.6->8.0, wide: 27.0->26.4, avg_c: 12.4->11.4`).
            - Fixed `step_pieces` alignment in `train_grpo.rs` and upgraded to **5-Ply Beam CRN-GRPO + Full 1,591 V6 2D `3×3` patterns** (Run #25-CPU).
          - **Colab Run #25-CPU (`train_grpo.rs`, 5-ply `beam=16` + Full V6 `1,591` sparse, 3,840 games → `model-spatial-grpo-v2`, 8-core CPU — FAST ELIMINATED)**:
            - Fixed 60-seed 5-ply `beam=16` val (`top=0` all iters): `Iter 0 BASE = 210.60 [196..235]` → `Iter 6 NEW BEST = 208.75 [186..237]` (`-1.85` pcs), then drifted back to `210–211`.
            - Strict same-binary 5-seed `fullmlp_w16` (`101..=105`): `spatial_bc4 = 184.20 [176..193]` (`cov=25.0, nar=8.6, wide=27.0`) vs `spatial_grpo_v2_5ply_v6 = 185.00 [176..194] (+0.80 pcs)` (`cov=29.0, nar=7.0, wide=24.8, avg_c=11.9`).
            - Fast-eliminated trajectory-level GRPO on `beam=16`: diverging trajectories with `rem_g`-matched baselines are NOT true same-state sibling Q-Advantages and fail to break out of the `183–185` ceiling in `fullmlp_w16`. Pivoting to **True Same-State Sibling-Action CRN Q-Advantage Policy Iteration (`train_sibling_q.rs`)**.
          - **Colab Run #26-CPU (`train_sibling_q.rs`, INVALID — physics & world-alignment bugs caught and fixed)**:
            - **Bug #1**: `spawn_from_hole_stream` wrote `0x3FF ^ (1 << hc)` without `EMPTY_ROW (0xFC00)` high bits, so `FastBoard::place_and_sift` (`row == FULL_ROW (0xFFFF)`) could NEVER clear newly spawned garbage rows during CRN rollouts (`VAL` collapsed to 60/60 topout in Rounds 2, 3, 5; best remained initial `bc4`).
            - **Bug #2**: When a world topped out immediately on spawn, `q_crn` included a failure penalty while `world_feats` skipped that world. Fixed both bugs and added physics + world-alignment unit tests before any further Colab runs.
          - **Colab Run #27-CPU (`train_sibling_q.rs` FIXED, 6 PI rounds × 160 states = 960 exact states, `K=8, W=8, dG=14, roll_beam=12` → `model-spatial-sibq-v2`, 8-core CPU)**:
            - Physics & world-alignment unit tests passed (`2/2`); `VAL=60` no longer collapsed (`top=0..1` across all 6 rounds, `top1=46–48%`, `ce=1.70–1.77`).
            - However, `VAL` drifted worse (`Round 0 BASE = 214.45 [193..254]` → `R1: 215.92` → `R2: 221.08` → `R3: 227.49 (top=1)` → `R4: 227.02` → `R5: 221.12` → `R6: 222.90 (top=1)`); `NEW BEST` guard cleanly skipped redundant `fullmlp_w16` A/B.
            - **Root-cause diagnosis**: (1) `w_adv=0.6` on noisy `dG=14` (~28-move) rollout spread drove `adv` up (`1.81 -> 2.55`), inflating 1-ply weights; (2) 1-ply afterstate training mismatches 5-ply beam leaf usage; (3) `roll_beam=12` (`~215`-piece policy) is ~31 pieces weaker than `fullmlp_w16 (184.20)`.
          - **Colab Run #28-CPU (`bench_legal ds_fullmlp`, DS-Bucketed Heuristic Beam Search + FULL-MLP PIMC, 5 seeds `101..=105`, 8-core CPU — FAST ELIMINATED)**:
            - `fullmlp_base_h8_w16_b28`: **`184.20 [176..193]`** (`cov=25.0, cov_nxt=15.0%, 662.1s`).
            - `fullmlp_ds4_w16_b20_c25`: `189.40 [183..196]` (`+5.20` pcs, `cov=33.2, 900.0s`).
            - `fullmlp_ds5_w16_b16_c25`: `187.40 [179..195]` (`+3.20` pcs, `cov=29.2, 984.1s`).
            - Fast-eliminated without tuning; pivoting to **Strong-Teacher `fullmlp_w16` (`184.20` pcs) Legal `p=5` Same-State Sibling Q-Advantage Expert Iteration (`train_exit_w16.rs`, Run #29-CPU)**.
          - **Colab Run #29-CPU (`train_exit_w16.rs`, 16 `fullmlp_w16` games = `2,564` train / `178` holdout states, Full V6-1591, pure relative Q-adv + listwise CE → `model-spatial-exit-w16-v1`, 8-core CPU — FAST ELIMINATED)**:
            - Teacher mean: `16/16 top=0 mean=185.50` (`1812.2s`).
            - Training dynamics revealed a critical structural mismatch: `ho_ce` dropped monotonically (`1.8725 -> 1.4760`) and `ho_adv` dropped (`0.5616 -> 0.4779`), YET `ho_top1` dropped (`62.9% -> 53.9%`) and 60-seed 5-ply `VAL` immediately jumped `+24` pcs (`208.80 -> 232.78 -> 224.23`, `top=0`); `NEW BEST` guard cleanly skipped `[3/3]` `fullmlp_w16` A/B.
            - **Unified Root-Cause Diagnosis (Runs #16, #25, #27, #29)**: Forcing a queue-blind static board evaluator `V(board, in_hand, unordered_avail_mask)` to fit 1-ply root Q-distributions of an 8-ply ordered-queue searcher (`fullmlp_w16`) shrinks/blurs board geometry weights to match compressed 8-ply spreads and cope with ordered-`next5` aliasing — lowering cross-entropy while degrading top-1 ranking and multi-ply leaf evaluation.
          - **Local Policy / Value Separation Research (`ordered_policy.rs` + `train_ordered_policy.rs`, Frozen BC-4 Leaf Value, Pure `last_pimc_reranked` Labels — NO Colab CU used)**:
            - Added uncontaminated `BeamSearcher::last_pimc_reranked()` (raw `pimc_scores` only, zero Stage-1 `rest_list` mixing) + `OrderedRootPolicy` v2 (`48×24` FiLM + 36-dim ordered-slot contour-compat features; 3/3 unit tests pass: zero future peeking, `QueueBlind` invariance, finite-diff gradient).
            - **Matched-Capacity 4-Game Independent Holdout (`687` states, fast local proxy `w4_h7_b8_fast=true`, mean=`195.42` — NOT equal to `fullmlp_w16`)**:
              - `Frozen BC-4 prior`: `top1=67.2%, mrr=0.7948, regret=0.340pc`
              - `QueueBlind` (matched capacity): `top1=69.0%, mrr=0.8014, regret=0.308pc, ce=1.1906`
              - `RawOrdered`: `top1=68.9%, mrr=0.8007, regret=0.310pc, ce=1.1911`
              - `OrderedCompat`: `top1=68.7%, mrr=0.8005, regret=0.307pc, ce=1.1902` (`swap_q12`: `top1=68.4%, regret=0.311pc, ce=1.1918`).
            - **24-Seed Legal `p=5` 5-Ply `beam=16` Integration (Frozen BC-4 Leaf)**:
              - `Frozen BC-4 BASE`: `24/24 top=0 mean=209.25 [195..229]`
              - `+QueueBlind prior (a=0.15)`: **`204.88 [192..218]` (`-4.38` pcs)**; `(a=0.35)`: `209.25`
              - `+OrderedCompat prior (a=0.15)`: **`205.04 [194..218]` (`-4.21` pcs)**; `(a=0.35)`: `207.62 (-1.62 vs BASE/Blind)`
            - **Fixed Piece-Index Bug (`fast::idx_to_color` `'I','O','T','S','Z','J','L'`, 4/4 unit tests pass) + True Same-7-Bag Counterfactual Teacher Test + 7-Condition Paired Decomposition (24 seeds, `a=0.15`, local)**:
              - **True Counterfactual Teacher Test (`30` verified same-7-bag states, re-running `root_pimc` on `swap(q1, q2)`)**: `teacher_best_move_flipped = 4/30 (13.3%)`, `mean_cf_regret = 0.085pc` — explains why ordered `q1<->q2` signal in root labels is small (`hold` absorbs local piece swaps).
              - **Retrained Fixed Holdout (`687` states, 4 independent games)**: `QueueBlind = 69.0% / 0.308pc` vs `RawOrdered = 68.9% / 0.310pc` vs `OrderedCompat (FIXED) = 68.6% / 0.310pc` (`input_perturb = 68.6% / 0.317pc`).
              - **7-Condition Paired Decomposition on 24-Seed Legal `p=5` 5-Ply `beam=16`**:
                - `1. BASE (Frozen BC-4 5ply)`: `209.25 [195..229]`
                - `2. Pure BC-4 1-ply prior`: `205.58 [194..222]` (`vsBASE = -3.67 ± 1.80, W/T/L = 15/0/9`)
                - `3. Random Init Policy`: `205.17 [194..222]` (`vsBASE = -4.08 ± 1.73, W/T/L = 16/1/7`)
                - `4. QueueBlind ResidualOnly`: `207.33 [196..226]` (`vsBASE = -1.92 ± 2.17, W/T/L = 15/1/8`)
                - `5. QueueBlind Full`: `204.88 [192..218]` (`vsBASE = -4.38 ± 2.31, W/T/L = 15/0/9`)
                - `6. OrderedCompat ResidOnly`: `209.79 [197..225]` (`vsBASE = +0.54 ± 2.34, W/T/L = 11/1/12`)
                - `7. OrderedCompat Full`: `204.83 [192..218]` (`vsBASE = -4.42 ± 2.16, W/T/L = 16/0/8`)
              - **Caveat on `ResidualOnly`**: Zeroing `w_bc4_skip` only removes the linear skip; `act_feat[31]` still feeds `bc4_delta` into the MLP, so `ResidualOnly` does not completely strip BC-4 information.
              - **Definitive Conclusion (FAST ELIMINATED)**: ~90% of the `-4.4` piece gain came from the **BC-4 1-ply skip prior (`-3.67 ± 1.80`, multi-depth regularization)** rather than the learned `OrderedCompat` residual (`+0.54 ± 2.34`). Fast-eliminating `OrderedRootPolicy` v2 cleanly with zero Colab CU spent.
            - **Fixed Same-7-Bag Counterfactual Teacher Test (explicit identical `next_bag_mask` via `FastAI::best_move_with_ctx`) + 40-Seed Fresh Independent Verification (`20001..=20040`, ZERO tuning)**:
              - `hold=Some` (`47` states, identical root action set): `flipped = 2/47 (4.3%)`, `comparable = 47, missing = 0 (0.0%)`, `mean_cf_regret = 0.030pc`.
              - `hold=None` (`3` states, root `did_hold` piece changes): `flipped = 3/3 (100.0%)`, `comparable = 2, missing = 1 (33.3%)`, `mean_cf_regret(comparable) = 1.125pc`.
              - **40 Fresh Seeds (`20001..=20040`, 5-ply `beam=16`, Frozen BC-4)**:
                - `BASE (a=0.00)`: `40/40 top=0 mean=209.85 [190..229]`
                - `Pure BC-4 1-ply a=0.10`: `206.57 [195..223]` (`-3.27 ± 1.78, 95%CI=[-6.77,+0.22], W/T/L=24/1/15`)
                - `Pure BC-4 1-ply a=0.15`: `206.53 [182..234]` (`-3.33 ± 1.89, 95%CI=[-7.03,+0.38], W/T/L=24/1/15`)
                - **`Pure BC-4 1-ply a=0.25`**: **`206.53 [190..224]`** (**`-3.33 ± 1.57, 95%CI=[-6.40,-0.25], W/T/L=25/1/14`** — statistically significant!)
              - Integrated opt-in `root_step1_prior_pct` (default `0`, exact `×100` scale) into `beam.rs` for strict same-binary `fullmlp_w16` A/B (`p0` vs `p08` vs `p15`, Run #30-CPU).
            - **Colab Run #30-CPU (`4c5d1da`, `bench_legal step1_prior 5 models/spatial_bc4.txt`) — FAST ELIMINATED**:
              - Strict same-binary 5-seed `fullmlp_w16` A/B (`101..=105`, all `top=0`):
                - `BASE (p0)`: **`184.20`** (`[101:180, 102:184, 103:176, 104:188, 105:193]`, `nds=62.40`, `cov_nxt=15.0%`)
                - `step1_p08`: `184.60` (`+0.40`, `[101:186 (+6), 102:182 (-2), 103:177 (+1), 104:189 (+1), 105:189 (-4)]`, `W/T/L=2/0/3`, `cov_nxt=16.4%`)
                - `step1_p15`: `186.20` (`+2.00`, `[101:187 (+7), 102:194 (+10), 103:178 (+2), 104:180 (-8), 105:192 (-1)]`, `W/T/L=2/0/3`, `cov_nxt=17.2%`)
              - **Conclusion**: While 1-ply prior dampened single-world 5-ply beam noise (`-3.33 ± 1.57`), formal 16-world `fullmlp_w16` already averages out leaf noise across 16 worlds; adding 1-ply myopic prior only adds bias (`cov_nxt` degraded `15.0% -> 16.4% -> 17.2%`). Fast-eliminated; pivoting to **Zero-Strategy-Fusion Information-Set MCTS (`ismcts.rs`)**.
            - **Zero-Strategy-Fusion SO-ISMCTS Prototype (`ismcts.rs`, `bench_ismcts.rs`, pure local CPU, ZERO Colab CU)**:
              - Implemented `IsMctsSearcher` (strictly truncates `queue[..6]`, decision nodes keyed strictly before chance events, chance branching strictly after observable garbage spawns / new piece draws; `2/2` unit tests pass).
              - **10 Fresh Independent Seeds (`20001..=20010`, all `top=0`)**:
                - `BASE_5ply_b16`: `196.40 [181..207]` (`7.3s`)
                - `PIMC_w4_h7_b8`: `193.70 [186..203]` (`42.7s`)
                - `ISMCTS s2400_d12_mean`: `192.70 [182..202]` (`21.1s`, `-1.00` vs PIMC, `2×` faster)
                - `ISMCTS s5000_d12_mean`: `191.10 [187..195]` (`41.2s`, `-2.60` vs PIMC, same time)
                - **`ISMCTS s2400_d12_bellman`**: **`190.00 [185..197]`** (`19.8s`, **`-3.70` vs PIMC, `2.2×` faster**!)
                - `leaf_obs_lookahead=2`: `190.20` (`+0.20`, `1.8×` slower → eliminated); `consbell (+100/√N)`: `195.10–196.60` (eliminated); `c_puct=0.8`: `195.50` (eliminated); `c_puct=2.5`: `189.90`.
              - **10-Seed `101..=110` Direct Comparison vs `fullmlp_w16` (`185.60`)**:
                - `s2400_d12_bellman`: `190.50 [176..201]` (`101..105: 183.60`, `106..110: 197.40`, `21.4s`)
                - `s5000_d12_mean`: `191.80 [177..202]` (`43.4s`)
                - `s5000_d12_bellman`: `194.20 [188..200]` (`41.4s`, `cov_nxt` jumped `17.2% -> 20.2%`)
                - `step_cost_cp` calibration (`sc=90: 195.70`, `sc=86: 193.10`) worsened 0ds waste (`nds: 65.1 -> 67.1`).
              - **Root Cause & Pivot**: Pure tree-based SO-ISMCTS beats matched-budget `PIMC_w4_h7_b8` (`-3.70` pcs in half the time), but hits the `9^k` chance-branching wall after 1–2 garbage spawns (truncating `ds=1` branches at depth `2–3` vs `fullmlp_w16`'s depth `8`).
            - **True Non-Clairvoyant CRN Rollout PIMC (`nc_rollout.rs`, `2/2` unit tests pass) — FAST ELIMINATED**:
              - Tested on `101..=110` (`W=18`, `K=12`, `p1` fast linear rollout policy): `NC_w18_h8_p1 = 232.90 [215..254]` (`39.5s`), `NC_w18_h12_p1 = 243.10 [227..260]` (`59.9s`, `+10.20` worse).
              - **Conclusion**: Rolling out a weak fast linear policy (`~260` pcs) for `8..12` steps degrades board quality too rapidly to guide `185`-piece play. Fast-eliminated cleanly with zero Colab CU spent.
            - **SO-ISMCTS v2: Full Observable Next-5 `vis_q`, True Throughput/Depth Diagnostics, Endgame Solver & Acyclic Transposition DAG (`ismcts.rs`, `4/4` unit tests pass)**:
              - Upgraded `DecisionNode` to store full observable `vis_q[..vis_len]` + `bag_mask` (zero `root_q` dependency in `expand_node`), added `test_ismcts_uses_full_next5_preview_information`, `solve_deterministic_endgame` (`rem_g <= 9 && rem_g == g_rows`), and acyclic `TransKey` DAG.
              - **20 Fresh Independent Seeds (`20001..=20020`, 2 CPU threads, all `top=0.0%`, `s=2400, d=12, bellman`)**:
                - `A_base_noSplit_noEG`: `192.60 [179..202]` (`wall=177.1s, 406.5 g/hr, 78,296 st/hr, avg_d=6.71, ps_d=0.64`)
                - `B_fullNext5_splitTail`: `208.90 [187..231]` (`wall=184.6s, avg_d=3.98, ps_d=0.22`, `+16.30±2.40, W/T/L=1/0/19` — fast-eliminated due to 7× branching on `next[4]` at `d=1`)
                - `C_noSplit_EG`: `192.50 [179..202]` (`wall=175.3s, 410.7 g/hr, avg_d=6.82, ps_d=0.64, eg=6.8`, `-0.10±0.10, W/T/L=1/19/0`)
                - **`D_noSplit_EG_TransDAG`**: **`190.60 [181..203]`** (`wall=161.8s, 445.0 g/hr, 84,825 st/hr, avg_d=7.12, ps_d=0.77, eg=6.8, tr=269.8`, **`-2.00±1.80, 95%CI=[-5.54,+1.54], W/T/L=13/1/6`** — faster, deeper post-spawn, and `-2.00` pcs better on 20 fresh seeds!).
            - **SO-ISMCTS v2.1: Edge-Local DAG Bellman Backup Fix (`ismcts.rs`, `5/5` unit tests) & Equal-Wall-Time Verification on Fresh `dev20` (`30001..=30020`, `test20: 40001..=40020` SEALED)**:
              - Fixed DAG Bellman backup to weight chance outcomes strictly by edge-local transition counts `(chance_key, child_id, edge_visits)` rather than `child.visits`; added minimal reproducible 2-parent shared-child + full-DAG conservation test (`test_ismcts_dag_edge_local_chance_weights_and_backup`).
              - **Equal Wall-Time Comparison on `dev20` (`30001..=30020`, 2 CPU threads, all `top=0.0%`)**:
                - `NoDAG_EG_s2400`: `192.25 [183..207]` (`wall=181.3s, 397.0 g/hr, avg_d=6.81, ps_d=0.70, cov=20.0%`)
                - `FixedDAG_EG_s2400`: `190.05 [178..199]` (`wall=162.3s, 443.7 g/hr, avg_d=7.11, ps_d=0.81, cov=17.6%`, `-2.20±1.63, W/T/L=12/0/8`)
                - **`FixedDAG_EG_s2650_eqW`** (matched wall-time `179.2s` vs `181.3s`): **`189.05 [177..199]`** (`avg_d=7.17, ps_d=0.85, tr=299.6`, **`-3.20±1.66, 95%CI=[-6.45,+0.05], W/T/L=13/1/6`**).
              - **Internal `max_actions` Ablation on `dev20` (`s=2400`)**: `a10 = 190.05 (ps_d=0.81)` vs `a6 = 190.15 (+0.10, ps_d=0.84)` vs `a4 = 191.05 (+1.00, ps_d=0.85)` — confirms `ps_d` bottleneck is 9-way garbage-spawn chance branching rather than action width.
            - **Small-Scale Self-Play Value Iteration (`train_ismcts_az.rs`, `40` self-play games `50001..=50040`, `s=800`, `mean=192.82`, `top=0/40`) — ALL REJECTED ON `dev20` (`s=1200`, `-1.50` pc gate)**:
              - Anchor-based `k`-step return $G_t^{(k)} = k + V_{\text{anchor}}(s_{t+k})$ + one-sided high-stack/topout risk floor (`peak_h`, `h>=12%`, `cov%`, `top%` tracked):
                - `Zero-Train BASE`: `191.35` (`top=0/20, peak_h=14.7, h12=34.7%, cov=17.3%`)
                - `k=8` anchor-boot: Huber `1.18->1.14`, `dev20=193.95 (+2.60±1.38, top=0/20, h12=36.7%, cov=20.7%, W/T/L=5/0/15)` — REJECTED.
                - `k=12` anchor-boot: Huber `1.36->1.32`, `dev20=191.65 (+0.30±1.51, top=0/20, h12=37.3%, cov=18.6%, W/T/L=13/0/7)` — REJECTED.
                - `k=16` anchor-boot: Huber `1.53->1.49`, `dev20=192.75 (+1.40±2.17, top=0/20, h12=36.1%, cov=19.2%, W/T/L=11/0/9)` — REJECTED.
              - **Conclusion**: Fine-tuning `spatial_bc4` (originally trained on `164.6`-pc `WG_ds`) on `192.82`-pc self-play trajectories degrades `cov_nxt` and `h>=12%` even when Huber loss drops. Kept `Zero-Train BASE` (`test20: 40001..=40020` remains completely untouched; zero Colab CU spent).
            - **SO-ISMCTS v2.2: DAG Shared-Child Parent Propagation + Chance-Node Progressive Widening (CPW) + Budget Scaling Diagnosis (`ismcts.rs`, `bench_ismcts.rs`, `6/6` `ismcts` / `81/81` total unit tests PASS)**:
              - **1. DAG Shared-Child Stale-Cache Fix**: Added `parents: Vec<(u32, u16)>` to `DecisionNode` and `propagate_bellman_to_all_parents` (exact reverse-depth topological propagation across acyclic DAG). Upgraded `test_ismcts_dag_edge_local_chance_weights_and_backup` with a 2-parent counterexample verifying `u1` immediately updates `1500.0 -> 1600.0` when shared `child_A` updates via `u2`.
              - **2. Chance-Node Progressive Widening (CPW)**: Caps distinct expanded chance outcomes at `ceil(c * (N+1)^alpha)` without ever merging distinct observable states; re-selects the least-visited existing child (strictly unbiased equal weighting among i.i.d. outcomes) and legally re-anchors subsequent sampling to `(bottom_hole_col(&b2), bag_mask)`. Verified via synthetic `M=63` chance-tree unit test (`test_cpw_synthetic_chance_tree_unbiased_and_convergent`: unbiased within `3.5*SE`, strictly decreasing RMSE across `N=10,50,200,1000`).
              - **3. Fresh `dev20` (`30001..=30020`, 2 CPU threads, all `top=0.0%`; `test20: 40001..=40020` SEALED)**:
                - `BASE_5ply_b16` (Frozen BC-4 deterministic 5-ply beam): `198.55 [185..213]` (`wall=66.2s, 1088.3 g/hr, cov=17.8%`)
                - `BASE_5ply_b32` (Frozen BC-4 deterministic 5-ply beam): `197.70 [191..205]` (`wall=103.1s, 698.1 g/hr, cov=18.1%`)
                - `A_trunc_noCPW_s2400` (`split_tail=false, cpw=OFF, dag_prop=true`): `190.25 [183..203]` (`wall=167.7s, 429.4 g/hr, avg_d=7.07, ps_d=0.82, cov=19.1%, tr=261.8`)
                - `B_trunc_CPW_1.0_0.5` (`split_tail=false, s=2400, cpw=(1.0,0.5)`): `188.75 [180..200]` (`wall=212.4s, 339.0 g/hr, avg_d=7.25, ps_d=1.14, cov=19.1%, tr=222.8`, `-1.50±1.60, W/T/L=13/1/6` vs `A`)
                - **`B_trunc_CPW_s1900_eqW`** (matched wall-time `169.0s` vs `A` `167.7s`): **`188.05 [180..200]`** (`g/hr=426.0, avg_d=7.06, ps_d=1.09, cov=17.6%, tr=168.3`, **`-2.20±1.05, 95%CI=[-4.25,-0.15], W/T/L=12/3/5`** vs `A`; **`-10.50±1.91, W/T/L=17/2/1`** vs `BASE_5ply_b16`; **`-9.65±1.33, W/T/L=19/0/1`** vs `BASE_5ply_b32`!).
              - **4. Full Legal `p=5` (`split_tail_preview=true`) Separate Tail-Preview CPW Ablation on `dev20` (`s=2400`)**:
                - `noCPW`: `208.90 (avg_d=3.98, ps_d=0.22)` -> `C_fullP5_CPW_1.0_0.5`: `205.80 (wall=220.7s, avg_d=4.20, ps_d=0.33, tr=115.6)` -> `C1_sepCPW(0.5,0.25)`: `194.80 (wall=268.9s, avg_d=5.61, ps_d=0.54, tr=35.3)` -> `C2_sepCPW(0.35,0.20)`: **`193.90`** (`wall=258.3s, avg_d=6.81, ps_d=1.02, tr=26.1`, `-11.90±1.88, W/T/L=18/0/2` vs `C_fullP5_CPW_1.0_0.5`).
                - **Diagnosis**: Separate tail CPW fully restored search depth (`avg_d: 3.98->6.81`, `ps_d: 0.22->1.02`), yet `C2` still trailed `B_trunc_CPW` by `+5.15±1.56` pcs (`W/T/L=4/2/14`) because eager `d=1..4` `next[4]` splitting adds single-sample variance across sibling actions and slashes DAG transposition sharing `9×` (`tr: 222.8 -> 26.1`).
              - **5. Budget Scaling Test on `30001..=30010` (`n=10, max_depth=16, cpw=(1.0,0.5)`) — CRITICAL SCALING WALL DISCOVERED**:
                - Bellman `min` (`backup_mode=1`): `S1200=191.50 (avg_d=6.66, ps_d=0.90)` -> `S2400=187.10 (avg_d=7.23, ps_d=1.19)` -> `S4800=189.60 (avg_d=7.84, ps_d=1.41)`.
                - Visit-Weighted DAG Value (`backup_mode=4`, zero `min` winner's curse + full DAG propagation): `S1200=189.70 (avg_d=6.42, ps_d=0.92)` -> `S2400=189.70 (avg_d=7.15, ps_d=1.07)` -> `S4800=189.70 (avg_d=7.72, ps_d=1.32)`.
                - **Next Diagnostic Priority**: Both backups plateau around `~188-190` across `4×` budget (`ps_d` only rises `0.92->1.32` because `cpw_alpha=0.5` expands 9 holes × 10 actions = 90 visits per post-spawn ply, plus potential `step_cost_cp=100` depth-drift and 1-ply linear candidate pruning `root_max_actions=16, max_actions=10`).
            - **SO-ISMCTS v2.3: CPW Probability Semantics Fix (`True-Sample-First Leaf-Eval CPW`), Non-Uniform/Board-Dependent Verification, `backup_mode=4` Audit & Honest CPW Elimination (`ismcts.rs`, `bench_ismcts.rs`, `81/81` unit tests PASS)**:
              - **1. Probability Bug Confirmed & Fixed**: Old `a7ba065` least-visited CPW replaced the sampled chance outcome before looking it up, distorting `P=[0.90,0.05,0.05], V=[0,100,100]` (`exact E[V]=10.00`) to `freq=[0.5000,0.2512,0.2487], E[V]=50.00, bias=+40.00, RMSE=40.00`. Replaced with **True-Sample-First Leaf-Eval CPW** (`ActionEdge::{unexp_visits, unexp_q_sum}`): always samples true legal chance outcome first; if already expanded follows child; if unexpanded and CPW cap reached, evaluates that exact unexpanded outcome directly as a leaf (zero probability distortion, exact visit conservation `term + unexp + sum(edge_local) == visits`).
              - **2. Verified Unbiasedness & Convergence (`audit_all` + `test_cpw_nonuniform_and_board_dependent_unbiased_and_convergent`)**:
                - `P=[0.90,0.05,0.05], E[V]=10.00`: `N=20: freq=[0.9015,0.0476,0.0509], E[V]=9.85, bias=-0.15, RMSE=6.96, unexp=18.0%` -> `N=100: bias=-0.05, RMSE=2.90, unexp=8.6%` -> `N=500: bias=-0.01, RMSE=1.38, unexp=6.0%` -> `N=2000: freq=[0.8997,0.0503,0.0501], E[V]=10.03, bias=+0.03, RMSE=0.71, unexp=3.0%`.
                - Real board-dependent heterogeneous hole costs (`min=900 cp` well-aligned vs `max=1300 cp` buried): zero finite-sample bias and strictly decreasing RMSE across `N=20,100,500,2000`.
              - **3. `backup_mode=4` Root Stability Audit (`45` identical midgame states from `30001..=30003`)**:
                - Root action change rate: `1200->2400 = 0.0% (0/45)`, `2400->4800 = 4.4% (2/45)`, `1200->4800 = 4.4% (2/45)`; root Q-ranking `Top-3 overlap = 83.0%`, `mean Spearman rho = 0.830`. Confirms `189.70 / 189.70 / 189.70` came from **95.6% policy lock-in** combined with `W/T/L = 5/0/5` cross-seed cancellation on the `4.4%` divergent moves.
              - **4. Honest `dev20` Paired A/B (`30001..=30020`, `test20: 40001..=40020` SEALED; explicit `FullP5Disclosure` vs `TruncTailApprox` naming) — CPW ELIMINATED**:
                - `TruncTailApprox_noCPW_s2400` (`cpw=OFF`): `190.25 [183..203]` (`wall=160.9s, 447.5 g/hr, avg_d=7.07, ps_d=0.82, cov=19.1%, tr=261.8`)
                - `TruncTailApprox_LeafCPW_s2400`: `192.00 [176..202]` (`wall=129.7s, avg_d=6.91, ps_d=0.58, cov=18.2%, tr=174.7`, `+1.75±1.47, W/T/L=4/3/13`)
                - **`TruncTailApprox_LeafCPW_s3000_eqW`** (matched wall-time `157.5s` vs `160.9s`): **`190.35 [177..200]`** (`avg_d=7.11, ps_d=0.60, cov=17.7%, tr=218.9`, **`+0.10±1.59, 95%CI=[-3.01,+3.21], W/T/L=10/0/10`** — `-2.20` pc gain completely vanished!)
                - `FullP5Disclosure_LeafCPW_s2400` (`split_tail=true, cpw=(1.0,0.5), cpw_tail=(0.35,0.20)`): `243.55 [217..261]` (`wall=46.8s, avg_d=1.98, ps_d=0.16, cov=27.4%` — unexpanded `next[4]` leaf termination collapses depth at `d=1`).
                - **Conclusion**: Honestly eliminated CPW (`cpw_alpha=0.0` default). The prior `-2.20` pc gain came purely from probability-distorting forced redirection to expanded children. Kept unbiased `TruncTailApprox_noCPW` (`FixedDAG + ParentProp`, `190.25` at `s=2400`, `189.05` at `s=2650`) as clean baseline.
            - **SO-ISMCTS v2.4: Clean `CPW=OFF` Scaling Baselines (`B1_BellMin` vs `B4_VisitW`), Root Stability, Candidate Recall & Same-Path Stratified TD Residual (`bench_ismcts.rs`, `30001..=30010`, `test20` SEALED)**:
              - **1. Unconfounded `CPW=OFF` Budget Scaling (`FixedDAG + ParentProp`, `TruncTailApprox`, `max_depth=16`, `n=10`, all `top=0.0%`)**:
                - `B1_BellMin` (`backup_mode=1`):
                  - `s=1200`: `190.80 [174..204]` (`wall=41.6s, 866 g/hr, avg_d=6.53, ps_d=0.60, cov=16.8%, tr=123.3`)
                  - `s=2400`: `189.70 [186..194]` (`wall=76.4s, 471 g/hr, avg_d=7.05, ps_d=0.83, cov=18.0%, tr=261.3`, `-1.10±2.78`)
                  - `s=4800`: **`187.70 [179..195]`** (`wall=150.6s, 239 g/hr, avg_d=7.66, ps_d=1.01, cov=19.8%, tr=593.1`, **`-3.10±3.43, W/T/L=6/1/3`** — monotonic scaling once biased CPW removed!).
                - `B4_VisitW` (`backup_mode=4`):
                  - `s=1200`: `192.70 [176..199]` (`wall=43.7s, 824 g/hr, avg_d=6.28, ps_d=0.56, cov=20.1%, tr=127.4`)
                  - `s=2400`: `189.60 [179..197]` (`wall=78.5s, 459 g/hr, avg_d=7.06, ps_d=0.75, cov=18.4%, tr=290.6`, `-3.10±2.35, W/T/L=7/1/2`)
                  - `s=4800`: `190.40 [182..196]` (`wall=155.7s, 231 g/hr, avg_d=7.63, ps_d=0.95, cov=18.3%, tr=652.3`, `-2.30±1.87, W/T/L=8/0/2` — trails `B1_s4800` by `+2.70` pcs at matched wall-time).
              - **2. Clean `CPW=OFF` Root Stability (`45` identical midgame states, `1200/2400/4800`) & Candidate Pruning Recall**:
                - `B1_BellMin`: `chg 1200->2400=13.3% (6/45)`, `2400->4800=4.4% (2/45)`, `1200->4800=13.3% (6/45)`, `Top3_ov=77.0%`, `Spearman=0.627`.
                - `B4_VisitW`: `chg 1200->2400=13.3% (6/45)`, `2400->4800=6.7% (3/45)`, `1200->4800=20.0% (9/45)`, `Top3_ov=83.7%`, `Spearman=0.804`.
                - **Candidate Pruning Recall (`root_max_actions=64` @ `s=2400`, avg `48.5` legal cands)**: Best-Q recall in 1-ply linear `top-16 = 100.0% (45/45)`, `top-10 = 100.0% (45/45)`, Most-visited recall in `top-16 = 100.0% (45/45)`. Rules out root candidate pruning as a bottleneck.
              - **3. Same-Path Stratified TD Residual (`n=1,898` transitions across 10 full `CPW=OFF` games, `delta_t = (100 + V_bc4(s_{t+1})) - V_bc4(s_t)`)**:
                - Overall: `k=1: +12.42±2.05 cp`, `k=2: +12.58±1.38 cp`, `k=4: +12.83±0.88 cp`, `k=8: +12.89±0.48 cp/ply`; global calibration `V_bc4(s_t) - 100*(T-t) = -1293.22±20.26 cp`.
                - **By Garbage Spawn (MAJOR FINDING)**: `n_spawn==0: -4.59±2.20 cp (n=1483)` vs **`n_spawn==1: +67.05±6.30 cp (n=172)`** vs **`n_spawn>=2: +77.56±4.89 cp (n=243)`** (`>10–15 sigma` spawn-transition jump!).
                - **By Line Clear**: `lines==0: +82.56±3.00 cp (n=663)` | `ds>0: -24.58±2.23 cp (n=990)` | `nds clear: -27.88±4.69 cp (n=245)`.
                - **By Board Height**: `rows<=6: +16.80±10.59 cp` | `7..=10: +20.69±2.96 cp` | `11..=13: +7.85±2.97 cp` | `rows>=14: -37.72±12.82 cp`.
            - **SO-ISMCTS v2.5: Exact Searcher-Encoding Causal TD Decomposition (`G=20` Game-Clustered SE), Fair Non-Circular Recall & `steady_g4` vs `exactJstrisG9` A/B (`ismcts.rs`, `bench_ismcts.rs`, `82/82` unit tests PASS; `test20` SEALED)**:
              - **1. Feature-Encoding Consistency Fix**: Exposed `IsMctsSearcher::avail_mask_from_vis` (`bag_mask` only OR'd when `vis_q.len() < 3`) and `eval_board_v_bc4`; added regression test `test_eval_board_v_bc4_matches_searcher_avail_mask_encoding`.
              - **2. Exact 3-Term Causal TD Decomposition (`td_causal_audit`, `dev20`, `G=20` games, `n=3,806` transitions, all SEs Game-Clustered, `delta = d_place + d_spawn + d_queue`) — DEBUNKS GARBAGE-SPAWN CORRECTION**:
                - `ALL transitions`: `total=+12.49±0.69 | place=+16.97±0.74 | spawn=-2.51±0.08 | queue=-1.96±0.28` (`k=1/2/4/8` clustered drift: `+12.49±0.69 / +12.68±0.69 / +12.88±0.68 / +12.96±0.66 cp/ply`; global `V_bc4 - 100*(T-t) = -1275.60±87.83 cp`).
                - **Joint `(n_spawn, ds, lines)`**: `sp=0, lines=0`: `total=+88.01±2.63 (place=+96.09, sp=0, q=-8.08)` | `sp=0, ds>0`: `total=-23.36±1.29 (place=-26.93, sp=0, q=+3.57)` | `sp=1, ds=1 (G=17, n=48)`: `total=-4.56±12.68 (place=-22.86, spawn=+2.24±2.21, q=+16.06)`.
                - **Spawn Events (`n_spawn>=1`, `n=814`)**: `rem_g>60: total=+73.47±5.00 (place=+95.48±4.90, spawn=-11.88±0.55, queue=-10.13±1.66)` | `31..=60: spawn=-11.89±0.58` | `<=30: spawn=-12.00±0.84` | `rows<=8: spawn=-14.67±0.93` | `9..=11: spawn=-10.14±0.36` | `>=12: spawn=-7.42±1.12`.
                - **Key Scientific Conclusion**: The apparent `+67~78 cp` jump on `n_spawn>=1` was **100% confounding**: 94.1% (`766/814`) of real spawns occur on `lines==0` (non-clearing) moves (`place=+95 cp`), while the pure causal effect of spawning garbage on the same board (`d_spawn = V2 - V1`) is actually **`-11.9 cp` (negative)**. **NO Garbage-Spawn Value Correction is warranted.**
              - **3. Fair Non-Circular Candidate Pruning Recall (`root_max_actions=64, root_min_visits_per_action=40, s=3000, CPW=OFF, n=45`)**:
                - Avg legal root cands: `48.5`; Fair Best-Q recall: `top-16 = 97.8% (44/45)`, `top-10 = 97.8% (44/45)`.
                - Tail (`>top-16`) beats `top-16`: **`>0cp = 0.0% (0/45)`**, **`>25cp = 0.0% (0/45)`**, **`>50cp = 0.0% (0/45)`**, **`mean Q regret = 0.00 cp`** (the 1/45 non-top-16 move was an exact Q tie). Decisively rules out root candidate pruning as a bottleneck.
              - **4. Exact Jstris `max_height=9` Refill vs `steady_g4=true` A/B on `dev20` (`s=2400, CPW=OFF, B1_BellMin`)**:
                - `steady_g4=true`: `190.60 [183..203]` (`wall=186.8s, avg_d=7.07, ps_d=0.83, cov=19.2%, tr=261.1`)
                - `exactJstrisG9` (`steady_g4=false`): `207.95 [178..232]` (`wall=168.6s, avg_d=4.53, ps_d=1.29, cov=20.0%, tr=70.4`, `+17.35±2.83, W/T/L=1/1/18`) — 5-row simultaneous refill creates `9^5 = 59,049`-way chance branching on every `lines==0` move, collapsing `avg_d` and DAG hits. Kept `steady_g4=true`.
            - **SO-ISMCTS v2.6: `G9ExactDynamics` Differential Tests vs `block-stacker`, `G4ApproxPlanning` / `G9ExactDynamics` Separation & `G4-proposal + G9-rerank` Hybrid Evaluation (`ismcts.rs`, `bench_ismcts.rs`, `83/83` unit tests PASS; `test20` SEALED)**:
              - **1. Transition Differential Tests (`test_g9_exact_dynamics_differential_vs_block_stacker`)**: Verified exact 100% agreement between `IsMctsSearcher` (`steady_g4=false` = `G9ExactDynamics`) and live `block_stacker::Stacker::hard_drop()` across line clear (`lines>0`, `g<4` & `g>=4`), no clear (`lines==0`, `g=4..9`), insufficient `rem_g` depletion, near-topout (`rows=16 + n_spawn=5 >= 20`), and endgame `rem_g==0`. Explicitly separated `G4ApproxPlanning` (`steady_g4=true`, finite-budget approximation) from `G9ExactDynamics` (`steady_g4=false`).
              - **2. `dev20` Equal Wall-Time 4-Way Comparison (`30001..=30020`, `CPW=OFF, B1_BellMin`, all `top=0.0%`)**:
                - `G4ApproxPlanning_s2400`: **`190.60 [183..203]`** (`wall=163.8s, 439 g/hr, nds=65.10, cov=19.2%, avg_d=7.07, ps_d=0.83, tr=261.1`)
                - `G9ExactDynamics_s2400`: `207.95 [178..232]` (`wall=168.6s, 427 g/hr, nds=72.00, cov=20.0%, avg_d=4.53, ps_d=1.29, tr=70.4`, `+17.35±2.83, W/T/L=1/1/18` vs `G4-only`)
                - `G4Prop_s1600_G9Rerank_K4W12M16` (CRN `W=12`, zero-peeking `M=16`-sim mini-search): `199.85 [191..210]` (`wall=158.0s, 456 g/hr, nds=68.70, cov=19.5%, avg_d=6.81, ps_d=0.61`, **`-8.10±3.12, W/T/L=15/0/5`** vs `G9-only`, but **`+9.25±1.64, W/T/L=1/0/19`** vs `G4-only`)
                - `G4Prop_s2200_G9Rerank_K4W16M0` (Control-Variate `Q_g4 + E_CRN[V_bc4(B_G9) - V_bc4(B_G4)]`, preserves full 7-ply `Q_g4`): `200.95 [189..215]` (`wall=159.8s, 451 g/hr, nds=69.30, cov=15.7%, avg_d=7.17, ps_d=0.65`, **`-7.00±2.94, W/T/L=14/2/4`** vs `G9-only`, but **`+10.35±1.62, W/T/L=1/0/19`** vs `G4-only`).
              - **3. Root-Cause Diagnosis**: Both hybrid rerankers beat `G9-only` by `-7.0` to `-8.1` pcs at matched wall-time, yet still trailed `G4-only` by `+9.3` to `+10.4` pcs. Crucially, even when full 7-ply `Q_g4` was preserved via Control-Variate delta (`M0`), `V_bc4` assigns a **`-11.9 cp` feature-attribution bonus** to `B_G9` (`g=9` post-refill) over `B_G4` (`g=4` mid-combo) for the same `rem_g` — actively inducing the G9 reranker to break combos (`nds: 65.1 -> 69.3`, `cov: 19.2% -> 15.7%`). Thus `G9` exact planning cannot beat `G4ApproxPlanning` using frozen `V_bc4` leaf values alone without fixing the `g_rows=4 vs 9` valuation bias or searching past the G9 refill without `9^5` branching collapse.
            - **SO-ISMCTS v2.7: Conditional Hole Sampling Fix, Full-Board `G9ExactDynamics` Differential Tests, `G4_s1600/s2200` Controls, Flip Audit & Two Targeted Fixes (`ismcts.rs`, `bench_ismcts.rs`, `84/84` unit tests PASS; `test20` SEALED)**:
              - **1. Exact Separation of Three Distinct Properties**:
                - *Conditional Hole Sampling Uniformity* (`sample_conditional_holes_from_offsets` + `test_hole_conditional_sampling_uniformity_and_old_bug_counterexample`, `N=90,000`): strictly uniform `1/9` over `{0..9}\{ph}` when `prev_h=Some(ph)` (old `(hole+1)%10` gave `~0.222` on col 4).
                - *Full-Board Transition Consistency Given Realized Holes* (`test_g9_exact_dynamics_differential_vs_block_stacker`): exact bit-for-bit match on `FastBoard::data[0..rows]`, `rows`, `garbage_rows`, `lines`, `ds`, `hold`, `rem_g`, and topout against live `block_stacker::Stacker::hard_drop()`.
                - *Information Limitation When Historical `CheeseCols::prev` Is Cleared & Untracked*: when all garbage rows are cleared (`g_rows == 0`), `bottom_hole_col(&b)` returns `None`; because historical cleared holes are not tracked across moves, the sampler falls back to uniform `1/10` on the first newly spawned row (and `1/9` thereafter).
              - **2. Accurate Naming & No-Rerank Controls (`g4_ctrl20` on `dev20`, all `top=0.0%`)**:
                - `G4ApproxPlanning_s1600`: `190.75 [184..203]` (`wall=123.8s, nds=65.25, cov=18.4%`) -> isolates `+9.10±1.51` (`1/1/18`) of `G4Prop_s1600_Step1G9_G4Mini16` (`199.85`) purely to G9 rerank.
                - `G4ApproxPlanning_s2200`: `190.35 [181..201]` (`wall=169.1s, nds=64.95, cov=18.6%`) -> isolates `+10.60±1.77` (`2/0/18`) of `G4Prop_s2200_1stOrderG9Diff` (`200.95`) purely to 1st-order G9 diff.
              - **3. Exact `FastPlace` Root-Flip Decision Audit (`g9_flip_audit`, `30001..=30005`, `926` moves; `IsMctsResult::best_place`)**:
                - `136` flips (`14.7%` of moves): **`74.3% (101/136)` `clear -> noclear`**, only `2.2% (3/136)` `noclear -> clear`, `23.5% (32/136)` `noclear -> noclear`.
                - Exact `FastPlace` match confirmed: `new_rank dist: #1=3, #2=115, #3=14, #4=4`, `mean dQ_G4 = -108.7 cp` (driven by `#1=3` low-visit candidates eligible under `max_v/8` but excluded by `G4-only`'s `max_v/4`), `mean dG9_new = -15.6 cp`, `mean n_spawn: 0.79 -> 2.38`. Single-flip paired continuation (`n=25`): `-1.40±0.93` pcs (`W/T/L=7/14/4`).
              - **4. Two Targeted Fixes on `dev20` (Matched Wall-Time, all `top=0.0%`) — G9 RERANK FORMALLY CLOSED**:
                - `Fix1_G9RiskGuard_NonNeg_s2200` (clamps `delta >= 0.0`): `193.70 [183..208]` (`wall=175.7s, nds=66.35, cov=18.0%`, `-7.25±1.84, W/T/L=16/1/3` vs `1stOrderG9Diff`, still `+3.35±2.00, W/T/L=7/0/13` vs `G4_s2200`).
                - `Fix2_G9ClearOrder_TieBreak_s2400`: `195.20 [174..218]` (`wall=185.0s, nds=67.00, cov=20.2%`, `+4.60±2.51, W/T/L=7/0/13` vs `G4_s2400`).
                - **Formal Closeout**: G9 root reranking hypothesis is falsified and permanently closed (`g9_rerank_topk = 0` default).
            - **v3.0 Direction B (Event-Driven ExpectiBeam), Direction C (Clean-Chain Miss Audit) & Shared-Seed Anchor (`expecti_beam.rs`, `bench_ismcts.rs`, `83/83` unit tests PASS; `test20` SEALED)**:
              - **Correction on Frozen BC-4 (`spatial_val.rs`)**: BC-4 is **NOT** 2D-blind — it already encodes `8×10` spatial cells, local hole contours, `1,591` sparse features, and `90` dense features. What it explicitly lacks at the leaf is **ordered `next5` piece-sequence input** (it only receives unordered 7-bit `avail_mask` + `in_hand`).
              - **1. Direction B — Event-Driven ExpectiBeam (`expecti_beam.rs`, `3/3` synthetic unit tests PASS)**:
                - Verified exact 9-way hole enumeration + conditional post-event policy (`test_expecti_beam_synthetic_chance_tree_exact_value_and_conditional_policy`), Hold (`hold==None` consuming 2 queue pieces) & `G9` early event trigger (`test_expecti_beam_hold_extra_queue_and_g9_event_trigger`), and `n_spawn=2` CRN unbiasedness for both stratified (`w=9000`) and non-multiple-of-9 (`w=10000`) worlds (`test_expecti_beam_nspawn2_crn_unbiased_and_convergent`).
                - *Calibration on `30001..=30005` (`n=5`, all `top=0.0%`)*: Initial `no_pe` linear prefix + unmatched boundary depth (`d=2 vs d=5` with `+12.5 cp/ply` drift) scored `EB_G4 = 203.60..212.20` (`6.5..9.4s`) and `EB_G9 = 240.40` (`13.0s`). Adding `full_mlp_prefix=true` + `fixed_horizon=Some(5)` improved `EB_G9` by **`-23.80` pcs** (`240.40 -> 216.60`) and `EB_G4` to `200.20` (`12.0s`). Extending to `max_det_depth=6, fixed_horizon=Some(7)` (using full visible `Next 5` + exact `|bag_mask|` / 9-way hole boundary) improved `EB_G4_d6_H7_b64_m4` to **`193.60 [189..199]`** (`27.2s`, `661 g/hr`), while widening to `b96` (`195.80`, `36.3s`) did not improve further.
                - *Full `dev20` A/B (`30001..=30020`, `n=20`, all `top=0.0%`)*:
                  - `BASE_5ply_b32`: `197.70` (`wall=103.1s`)
                  - `EB_G4_d6_H7_b64_m4`: **`194.20 [181..205]`** (`wall=95.7s, 752.6 g/hr, nds=66.50, cov=17.6%, avg_d=5.84`, beats `BASE_5ply_b32` by `-3.50` pcs in less wall-time, but **`+3.95±1.62, 95%CI=[+0.77,+7.13], W/T/L=4/1/15`** vs `G4Approx_ISMCTS_s2400`)
                  - `EB_G4_d6_H7_b64_m6`: `195.25 [181..208]` (`wall=110.0s, 654.8 g/hr, nds=66.85, cov=17.9%`, **`+5.00±1.59, W/T/L=4/1/15`** vs MCTS)
                  - `G4Approx_ISMCTS_s2400`: **`190.25 [183..203]`** (`wall=166.3s, 433.0 g/hr, nds=64.95, cov=19.1%, avg_d=7.07, ps_d=0.82, tr=261.8`).
                - *Conclusion*: Exact single-event `H=7` ExpectiBeam is fast (`753 g/hr`) and beats `BASE_5ply_b32`, but cannot beat `G4Approx_ISMCTS_s2400` (`190.25`) because MCTS allocates budget asymmetrically to `d=7..12` via its Transposition DAG.
              - **2. Shared-Seed Anchor vs `fullmlp_w16` (`101..=105`, `n=5`, all `top=0.0%`)**:
                - On `30001..=30002`, `fullmlp_w16_h8_b28_cvar25` exceeded `600s` (>10 min/game on 2 vCPUs, **>35× slower** than `G4Approx_ISMCTS_s2400`'s `~16s`/game).
                - Evaluated `G4Approx_ISMCTS_s2400` and `ExpectiBeam` directly on the historical `101..=105` seeds: `G4Approx_ISMCTS_s2400 = 190.00 [180..197]` (`wall=46.5s, 387.4 g/hr`) vs historical `fullmlp_w16 = 184.20` (`+5.80` pc gap at >35× lower compute); `EB_G4_d6_H7_b64_m6 = 197.00` (`33.9s`).
              - **3. Direction C — Visible `Next 5` Midgame Clean-Chain Miss Diagnostic (`clean_chain_diag`, `30001..=30005`, `813` midgame states, `rem_g > 15`, zero peeking)**:
                - `ds >= 2, cov_nxt == 0`: available `512/813 (63.0%)`, missed only **`38/512 (7.4%)`** (`92.6%` already captured by `SO-ISMCTS`); paired fork (`n=23`, `0` topouts): `delta(chain - ismcts) = -2.57±1.35 pc`.
                - `ds >= 3, cov_nxt == 0`: available `129/813 (15.9%)`, missed `12/129 (9.3%)`; paired fork (`n=7`, `0` topouts): **`delta(chain - ismcts) = +6.29±3.14 pc`** (forcing missed 3-line chains actually hurts!).
                - *Conclusion*: Midgame missed clean downstack chains are **NOT** the primary bottleneck; falsified Direction C tactical heuristic.
              - **4. Next Priority — Direction A (Controlled Leaf Value Ablation)**: Compare `BC-4 baseline` vs `BC-4 + Ordered Next 5` vs `CNN-only` vs `CNN + Ordered Next 5` on matched dataset/targets (`test20` strictly sealed).
            - **v3.1 Direction B/C Rigorous Closeout & Direction A Ordered Next-5 Information Gap Verification (`expecti_beam.rs`, `bench_ismcts.rs`, `83/83` unit tests PASS; `test20` SEALED)**:
              - **1. Direction C v2 (`clean_chain_diag` with G9 height-shift approximation, exact full `FastPlace` equality `(color_idx, did_hold, tf, norm_i, norm_j)`, separate `avail / step1_match / actual_exec`, and separate `Fork-Step1` vs `Fork-FullSeq`; `30001..=30005`, `813` midgame states, `wall=409.4s`)**:
                - *Physical Caveat*: `apply_g9_height_shift` used fixed opaque `0xFDFF` sentinel rows rather than true random hole sampling; therefore `full_seq_legal_on_real_G9 = 30/30 (100.0%)` only verifies that the candidate placement sequence remained legal on the real post-spawn board, NOT that realized downstack count & `cov_nxt` matched the deterministic estimate. (`0` topouts across all 3 fork arms `mcts / step1 / full`).
                - `ds >= 2, cov_nxt == 0`: `avail=512/813 (63.0%)`, `step1_match=474/512 (92.6%)`, `actual_exec=376/512 (73.4%)`; missed forks (`n=23`): `Fork-Step1 = -1.78±1.46 pc`, `Fork-FullSeq = -1.57±1.43 pc` (not significant).
                - `ds >= 3, cov_nxt == 0`: `avail=129/813 (15.9%)`, `step1_match=117/129 (90.7%)`, `actual_exec=71/129 (55.0%)`; missed forks (`n=7`): `Fork-Step1 = +5.29±3.01 pc`, `Fork-FullSeq = +9.00±4.04 pc` (forcing full 3-line chain significantly hurts).
                - **Formal Verdict**: Direction C cleanly falsified and retired.
              - **2. Direction B (`ExpectiBeam`) Leaf-Depth Histogram, Drift Calibration & True Matched Wall-Time `dev20` Closeout**:
                - *Leaf-depth histogram (`expecti_diag`, `30001..=30005`)*: `EB_G4_d6_H7_b64_m4` (`mean_leaf_d=6.73`): `d3=0.2%, d4=1.1%, d5=2.3%, d6=18.0%, d7=78.3%`; `b96_m8_pw6` (`mean_leaf_d=6.79`): `d6=17.0%, d7=81.2%`.
                - *Depth-drift calibration (`step_cost_cp: 100.0 -> 87.5`)* improved `30001..=30005` by `-2.60` to `-3.00` pcs, **but vanished on full `dev20` (`30001..=30020`, `top=0.0%`)**:
                  - `G4Approx_ISMCTS_s2400`: **`190.25 [183..203]`** (`wall=165.0s, 436.2 g/hr, avg_d=7.07`)
                  - `EB_G4_d6_H7_b64_m4_s87.5`: `194.55 [186..208]` (`wall=91.3s, 788.5 g/hr, +4.30±1.66, W/T/L=4/1/15`)
                  - `EB_G4_d6_H7_b96_m8_pw6_s87.5` (**true matched Wall-Time: `170.9s` vs `165.0s`**): **`194.55 [183..203]`** (`wall=170.9s, 421.4 g/hr`, **`+4.30±1.52, 95%CI=[+1.33,+7.27], W/T/L=5/1/14`**).
                - **Formal Verdict**: Direction B cleanly concluded — single-event `H=7` ExpectiBeam plateaus at `~194.2..194.6` even at matched `171s` Wall Time.
              - **3. Direction A Pre-Test — Ordered `Next 5` Information Gap Test (`next5_gap_diag`, training seeds `10001..=10010`, `50` midgame states × `6` legal `next1..5` permutations, paired-CRN `G4_s1200` teacher, `wall=39.2s`)**:
                - `BC-4` max aliasing diff across permutations: **`0.0000 cp`** (exact 0).
                - Within-state expected-cost range (`max - min`): **`mean = 206.9 cp (2.07 pc)`**, `median = 175.0 cp`, `p90 = 390.0 cp (3.90 pc)`; within-state SD = **`84.7 cp (0.85 pc)`**; `96.0% (48/50)` states `>= 50 cp`, `82.0% (41/50)` states `>= 100 cp`.
                - Root action flip rate (`perm_k vs perm_0`): **`42.8% (107/250)`**; **`82.0% (41/50)`** of states flip optimal root move solely from `Next 5` reordering.
                - **Decision**: Information gap is massive and decision-critical -> proceed immediately to **Direction A lightweight `BC-4 + Ordered Next 5` incremental residual model**, followed by controlled `CNN-only` vs `CNN + Ordered Next 5` comparison on identical data/targets (`test20` sealed).
            - **v3.2 Rigorous `next5_gap_diag` v2 (True External-Seed CRN + 7-Bag Verified + Real G9 Continuation) & Minimal `BC-4 + Ordered Next-5 Residual` Prototype (`ismcts.rs`, `ordered_val.rs`, `train_ordered_val.rs`, `84/84` unit tests PASS; `test20` SEALED)**:
              - **1. `next5_gap_diag` v2 (`10001..=10010`, `50` midgame states, `300/300` full-history 7-bag verified, `bag_mask_eq = 100%`, true `external_base_seed` CRN, `wall=183.1s`)**:
                - `BC-4` max aliasing diff: **`0.0000 cp`**.
                - *Sampling Noise Control (identical `perm_0`, 6 different external seeds)*: `best_q range = 13.7 cp`, `best_q SD = 5.3 cp`, `fixed_cand_a0 SD = 6.0 cp`, `root_flip = 21/250 (8.4%)`.
                - *True Paired-CRN 7-Bag-Legal Permutations (fixed `external_base_seed`, identical `bag_mask`)*: `best_q range = 180.3 cp (1.80 pc)` (**13.2× noise**), `best_q SD = 71.5 cp` (**13.5× noise**), `fixed_cand_a0 range = 197.6 cp / SD = 78.2 cp` (**13.0× noise**), cross-perm paired regret `Q(a0|pk) - Q(ak|pk)` (`n=250`) = **`+29.3±4.4 cp`** (**6.7 SE**), `root_flip = 88/250 (35.2%)` (**4.2× noise**; `70.0%` states flip).
                - *Real G9 `Stacker` Continuation Cost on Flipped States (`n=25`, `0` topouts)*: `delta(ak_wrong_order - a0_true_order) = +1.44±1.06` real pieces.
              - **2. Minimal Direction A Prototype (`OrderedValueResidual`: `96 -> 48 (ReLU) -> 1`, zero-init head, `max_h >= 18` safety floor, `models/ordered_val_v1.txt`)**:
                - *Data (`G4_s1200` teacher, `visits >= 8`)*: `train = 1,700` groups (`7,107` siblings, `10001..=10020`, `85.9s`), `val = 703` groups (`2,963` siblings, `20001..=20008`, `36.1s`); `train MC global offset (real_rem_cp - V_bc4) = +1279.5 cp` (centered to prevent residual saturation).
                - *Held-out Validation (`20001..=20008`)*: Frozen BC-4 `pair_acc=63.43%, pair_MAE=111.5cp, top1=69.13%`. At `ep=1` (`|res|=31.7cp`): `pair_acc=63.88% (+0.45%), pair_MAE=110.2cp (-1.3cp), top1=69.27% (+0.14%)`. Best `pair_MAE` checkpoint (`ep=12`, `|res|=123.2cp`): `pair_MAE=100.4cp (-11.1cp)` but `pair_acc=63.15% (-0.29%)` and `top1=63.58% (-5.55%)` (Huber `pair_MAE` compressed `V_bc4` scale rather than improving top-1 ranking).
                - *Fixed-Budget Legal `p=5` `dev20` (`30001..=30020`, `s=2400`, `top=0.0%`) A/B*:
                  - `Frozen_BC4_s2400`: `190.25 [183..203]` (`nds=64.95, cov=19.1%, wall=168.2s, 428.0 g/hr`)
                  - `BC4_plus_OrdNext5_s2400` (`ep=12`): **`189.90 [183..202]`** (`nds=64.90, cov=16.9%, wall=198.9s, 362.0 g/hr`, **`-0.35±1.64, 95%CI=[-3.57,+2.87], W/T/L=10/2/8`** — neutral within noise, confirms `pair_MAE` reduction alone does not translate to strong gameplay gains without improving `pair_acc`/`top1` and adding counterfactual permutation supervision).
            - **v3.3 Direction A Controlled Study: Train–Inference Distribution Mismatch Audit, `Queue-Blind` Placebo vs `Ordered` × 3 Losses + 7-Bag CF & Independent `Val8` Fixed-Budget / Matched Wall-Time A/B (`ismcts.rs`, `ordered_val.rs`, `train_ordered_val.rs`, `84/84` unit tests PASS; `test20` SEALED)**:
              - **1. `chosen_idx: Option<usize>` Fix**: `missing_chosen = 0/1336 (0.0%)` with full 5-field `FastPlace` match (`visits >= 20`).
              - **2. Train–Inference Distribution Mismatch Audit (`n = 3,953,457` real MCTS leaf evals vs `4,570` `d=1` training siblings)**:
                - `Train_Siblings`: `g_rows=7.30, rows=10.37, rem_g=51.9, hold=99.3%, post_spawn=0.0%`, `vis_len: [4: 0.7%, 5: 99.3%]`.
                - `Real_MCTS_Leaves`: `g_rows=4.93, rows=7.99, rem_g=49.0, hold=100.0%, post_spawn=37.5%`, **`vis_len: [1: 83.1%, 2: 7.1%, 3: 5.2%, 4: 3.2%, 5: 1.5%]`**.
                - *Key Mechanistic Finding*: Because `G4Approx_ISMCTS` searches to `avg_d = 7.07`, the search tree itself already consumes `Next 5` during plies `1..5` — **`83.1%` of real MCTS leaves only have `vis_len == 1`**, so an Ordered-Next-5 leaf value residual has almost no ordered preview left at inference time and operates out-of-distribution (`37.5%` post-spawn, `vis_len=1`).
              - **3. Queue-Blind Placebo vs Ordered Residual (identical `96 -> 48 -> 1` capacity, `visits >= 20`, `val` `20001..=20008`, `568` groups + `32` verified 7-bag CF groups)**:
                - `Frozen_BC4`: `acc=54.70%, top1=64.08%, regret=28.9cp, mae=106.8cp, cf_acc=0.0%`.
                - `PairLog_QueueBlind` (`ep=2`): `acc=55.42% (+0.73%), top1=64.08%, regret=28.3cp (-0.6cp), mae=105.3cp`.
                - `PairLog_Ordered` (`ep=2`): `acc=55.49% (+0.79%), top1=64.08%, regret=27.9cp (-1.0cp), mae=105.3cp, cf_acc=50.5%` (chance = `50%`; almost all `+0.73%` acc came from Queue-Blind capacity, not ordering!).
                - `ListCE_QueueBlind` (`ep=1`): `acc=55.09% (+0.40%), top1=64.44% (+0.35%), regret=28.7cp (-0.1cp)`; `ListCE_Ordered` & `ListCE_Ordered+7BagCF` peaked at `ep=0` (`|res|=0.0cp`).
              - **4. Independent `Val8` (`20001..=20008`, `n=8`, `top=0.0%`) Fixed-Budget & Matched Wall-Time + Per-Leaf Latency**:
                - `Frozen_BC4_s2400`: **`189.25 [180..199]`** (`wall=68.0s, 51,626 sims/s, 42.4 us/leaf`).
                - `Frozen_BC4_s2850_eqW`: `191.00 [184..197]` (`wall=80.5s, 52,271 sims/s, 42.0 us/leaf, +1.75±1.84`).
                - `ListCE_QueueBlind_s2400`: `191.50 [181..198]` (`wall=76.5s, 46,351 sims/s, 48.5 us/leaf, +2.25±1.51, 2/0/6`).
                - `ListCE_Ordered_s2400` / `ListCE_Ord+7BagCF_s2400` (`ep=0`, zero residual): `189.25` (`wall=77.4s/76.9s, 45,356 sims/s, 48.0 us/leaf` -> `+5.6 us/leaf` pure feature/eval overhead).
              - **5. Gate Verdict**: Ordered leaf value residual failed to outperform Queue-Blind Placebo; **STOP** Ordered-Next-5 leaf residual & do NOT invest in CNN+Ordered leaf models until addressing the real `vis_len==1, post_spawn=37.5%` MCTS leaf distribution.














---

## 4. Roadmap

1. **Direct Legal `p=5` Policy Optimization (`opt_legal.rs` → `models/spatial_es1.txt`)**:
   - Run 35+ Antithetic-ES generations directly minimizing Legal `p=5` piece count (eliminating Ridge shrinkage and teacher confounding), then verify held-out `101..=105` with both `b=120` beam and `linfast_nope` flat `h=8` PIMC.
2. **Non-Clairvoyant Rollout PIMC (Zero Strategy Fusion)**:
   - Replace clairvoyant deep determinized search with fast non-clairvoyant `p=5` rollouts inside CRN worlds so deeper lookahead improves rather than degrades Legal play.
3. **Break Legal `p=5` Through `180 -> 170 -> <= 161` Pieces**:
   - Validate all breakthroughs across `5 -> 20 -> 40` held-out seeds and continuously commit/push progress.
