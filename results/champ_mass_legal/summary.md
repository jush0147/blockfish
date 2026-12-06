# Champion Mass Legal 100L Simulation Summary (N=125 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `125` (Completed: `125`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.28** | 186.93 |
| Median (P50) | 186.0 | 187.0 |
| Std | 5.07 | 5.38 |
| Min (PB) / Max | **174** / 198 | 172 / 201 |
| P1 / P5 / P10 | 177.0 / 178.0 / 180.0 | 172.7 / 177.2 / 180.0 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 16 | 12.80% | 14 | 11.20% |
| `<= 175` | 1 | 0.80% | 3 | 2.40% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 125 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-0.65 ± 0.58`** (95% CI: `[-1.79, +0.49]`)
- **W / T / L**: **`66` W (52.8%)** / `7` T (5.6%) / `52` L (41.6%)
- **Diff Quantiles**: Min `-18` | P10 `-8.6` | P25 `-5.0` | Median `-1.0` | P75 `+4.0` | P90 `+8.0` | Max `+15` (Std `6.52`)
- **Diff Histogram**: `<= -15`: 1 | `-14..-10`: 11 | `-9..-5`: 27 | `-4..-1`: 27 | `0 (tie)`: 7 | `+1..+4`: 21 | `+5..+9`: 23 | `>= +10`: 8

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100121` | **174** | 187 | -13 | 159 | 59 | 479.3 |
| 2 | `100010` | **177** | 185 | -8 | 160 | 60 | 491.5 |
| 3 | `100012` | **177** | 177 | +0 | 159 | 59 | 487.1 |
| 4 | `100040` | **177** | 182 | -5 | 159 | 59 | 484.2 |
| 5 | `100066` | **177** | 172 | +5 | 159 | 59 | 456.5 |
| 6 | `100103` | **177** | 175 | +2 | 160 | 60 | 502.7 |
| 7 | `100076` | **178** | 176 | +2 | 160 | 60 | 489.5 |
| 8 | `100096` | **178** | 182 | -4 | 160 | 60 | 509.2 |
| 9 | `100097` | **178** | 185 | -7 | 160 | 60 | 490.9 |
| 10 | `100050` | **179** | 191 | -12 | 161 | 61 | 342.8 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `3929.1s` (`1.09 hr`)
- **Throughput**: **`68.7 games/hr`** (`52.4s / game`)
- **Remaining**: to `100`: 0 games (~0.0h) | to `500`: 375 games (~5.46h) | to `1000`: 875 games (~12.73h) | to `5000`: 4875 games (~70.94h)
