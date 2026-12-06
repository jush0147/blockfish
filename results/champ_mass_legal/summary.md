# Champion Mass Legal 100L Simulation Summary (N=400 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `400` (Completed: `400`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.32** | 187.10 |
| Median (P50) | 186.0 | 187.0 |
| Std | 5.26 | 5.45 |
| Min (PB) / Max | **171** / 202 | 172 / 204 |
| P1 / P5 / P10 | 176.0 / 177.0 / 180.0 | 175.0 / 178.0 / 180.0 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 52 | 13.00% | 47 | 11.75% |
| `<= 175` | 4 | 1.00% | 8 | 2.00% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 400 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-0.78 ± 0.31`** (95% CI: `[-1.39, -0.16]`)
- **W / T / L**: **`205` W (51.2%)** / `32` T (8.0%) / `163` L (40.8%)
- **Diff Quantiles**: Min `-18` | P10 `-9.0` | P25 `-5.0` | Median `-1.0` | P75 `+3.2` | P90 `+7.0` | Max `+22` (Std `6.27`)
- **Diff Histogram**: `<= -15`: 7 | `-14..-10`: 28 | `-9..-5`: 77 | `-4..-1`: 93 | `0 (tie)`: 32 | `+1..+4`: 80 | `+5..+9`: 65 | `>= +10`: 18

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100385` | **171** | 185 | -14 | 157 | 57 | 480.3 |
| 2 | `100121` | **174** | 187 | -13 | 159 | 59 | 479.3 |
| 3 | `100229` | **175** | 188 | -13 | 159 | 59 | 472.5 |
| 4 | `100399` | **175** | 181 | -6 | 158 | 58 | 495.9 |
| 5 | `100148` | **176** | 188 | -12 | 159 | 59 | 495.6 |
| 6 | `100166` | **176** | 183 | -7 | 159 | 59 | 480.2 |
| 7 | `100223` | **176** | 180 | -4 | 160 | 60 | 490.9 |
| 8 | `100297` | **176** | 192 | -16 | 159 | 59 | 528.9 |
| 9 | `100314` | **176** | 179 | -3 | 159 | 59 | 502.6 |
| 10 | `100341` | **176** | 181 | -5 | 160 | 60 | 475.0 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `18617.7s` (`5.17 hr`)
- **Throughput**: **`67.7 games/hr`** (`53.2s / game`)
- **Remaining**: to `100`: 0 games (~0.0h) | to `500`: 100 games (~1.48h) | to `1000`: 600 games (~8.87h) | to `5000`: 4600 games (~67.97h)
