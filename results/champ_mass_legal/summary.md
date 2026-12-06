# Champion Mass Legal 100L Simulation Summary (N=150 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `150` (Completed: `150`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.26** | 186.72 |
| Median (P50) | 186.0 | 187.0 |
| Std | 5.03 | 5.53 |
| Min (PB) / Max | **174** / 198 | 172 / 201 |
| P1 / P5 / P10 | 176.5 / 177.4 / 179.9 | 172.5 / 177.0 / 180.0 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 19 | 12.67% | 20 | 13.33% |
| `<= 175` | 1 | 0.67% | 4 | 2.67% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 150 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-0.46 ± 0.54`** (95% CI: `[-1.51, +0.59]`)
- **W / T / L**: **`78` W (52.0%)** / `9` T (6.0%) / `63` L (42.0%)
- **Diff Quantiles**: Min `-18` | P10 `-9.0` | P25 `-5.0` | Median `-1.0` | P75 `+4.8` | P90 `+8.0` | Max `+15` (Std `6.58`)
- **Diff Histogram**: `<= -15`: 1 | `-14..-10`: 13 | `-9..-5`: 31 | `-4..-1`: 33 | `0 (tie)`: 9 | `+1..+4`: 25 | `+5..+9`: 27 | `>= +10`: 11

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100121` | **174** | 187 | -13 | 159 | 59 | 479.3 |
| 2 | `100148` | **176** | 188 | -12 | 159 | 59 | 495.6 |
| 3 | `100010` | **177** | 185 | -8 | 160 | 60 | 491.5 |
| 4 | `100012` | **177** | 177 | +0 | 159 | 59 | 487.1 |
| 5 | `100040` | **177** | 182 | -5 | 159 | 59 | 484.2 |
| 6 | `100066` | **177** | 172 | +5 | 159 | 59 | 456.5 |
| 7 | `100103` | **177** | 175 | +2 | 160 | 60 | 502.7 |
| 8 | `100127` | **177** | 173 | +4 | 160 | 60 | 487.8 |
| 9 | `100076` | **178** | 176 | +2 | 160 | 60 | 489.5 |
| 10 | `100096` | **178** | 182 | -4 | 160 | 60 | 509.2 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `5304.2s` (`1.47 hr`)
- **Throughput**: **`67.9 games/hr`** (`53.0s / game`)
- **Remaining**: to `100`: 0 games (~0.0h) | to `500`: 350 games (~5.16h) | to `1000`: 850 games (~12.52h) | to `5000`: 4850 games (~71.46h)
