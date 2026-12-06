# Champion Mass Legal 100L Simulation Summary (N=500 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `500` (Completed: `500`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.07** | 187.11 |
| Median (P50) | 186.0 | 187.0 |
| Std | 5.27 | 5.43 |
| Min (PB) / Max | **170** / 202 | 172 / 204 |
| P1 / P5 / P10 | 175.0 / 177.0 / 179.0 | 175.0 / 178.0 / 180.0 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 71 | 14.20% | 58 | 11.60% |
| `<= 175` | 6 | 1.20% | 8 | 1.60% |
| `<= 170` | 1 | 0.20% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 500 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-1.04 ± 0.29`** (95% CI: `[-1.60, -0.48]`)
- **W / T / L**: **`261` W (52.2%)** / `36` T (7.2%) / `203` L (40.6%)
- **Diff Quantiles**: Min `-18` | P10 `-9.1` | P25 `-5.0` | Median `-1.0` | P75 `+3.0` | P90 `+7.0` | Max `+22` (Std `6.39`)
- **Diff Histogram**: `<= -15`: 8 | `-14..-10`: 42 | `-9..-5`: 98 | `-4..-1`: 113 | `0 (tie)`: 36 | `+1..+4`: 106 | `+5..+9`: 74 | `>= +10`: 23

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100458` | **170** | 178 | -8 | 157 | 57 | 431.3 |
| 2 | `100385` | **171** | 185 | -14 | 157 | 57 | 480.3 |
| 3 | `100121` | **174** | 187 | -13 | 159 | 59 | 479.3 |
| 4 | `100229` | **175** | 188 | -13 | 159 | 59 | 472.5 |
| 5 | `100399` | **175** | 181 | -6 | 158 | 58 | 495.9 |
| 6 | `100499` | **175** | 187 | -12 | 159 | 59 | 429.7 |
| 7 | `100148` | **176** | 188 | -12 | 159 | 59 | 495.6 |
| 8 | `100166` | **176** | 183 | -7 | 159 | 59 | 480.2 |
| 9 | `100223` | **176** | 180 | -4 | 160 | 60 | 490.9 |
| 10 | `100297` | **176** | 192 | -16 | 159 | 59 | 528.9 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `23869.6s` (`6.63 hr`)
- **Throughput**: **`67.9 games/hr`** (`53.0s / game`)
- **Remaining**: to `100`: 0 games (~0.0h) | to `500`: 0 games (~0.0h) | to `1000`: 500 games (~7.37h) | to `5000`: 4500 games (~66.3h)
