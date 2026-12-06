# Champion Mass Legal 100L Simulation Summary (N=475 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `475` (Completed: `475`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.09** | 187.13 |
| Median (P50) | 186.0 | 187.0 |
| Std | 5.21 | 5.47 |
| Min (PB) / Max | **170** / 202 | 172 / 204 |
| P1 / P5 / P10 | 175.7 / 177.0 / 179.0 | 175.0 / 178.0 / 180.0 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 64 | 13.47% | 55 | 11.58% |
| `<= 175` | 5 | 1.05% | 8 | 1.68% |
| `<= 170` | 1 | 0.21% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 475 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-1.04 ± 0.29`** (95% CI: `[-1.60, -0.47]`)
- **W / T / L**: **`249` W (52.4%)** / `34` T (7.2%) / `192` L (40.4%)
- **Diff Quantiles**: Min `-18` | P10 `-9.0` | P25 `-5.0` | Median `-1.0` | P75 `+3.0` | P90 `+7.0` | Max `+22` (Std `6.32`)
- **Diff Histogram**: `<= -15`: 8 | `-14..-10`: 38 | `-9..-5`: 94 | `-4..-1`: 109 | `0 (tie)`: 34 | `+1..+4`: 100 | `+5..+9`: 72 | `>= +10`: 20

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100458` | **170** | 178 | -8 | 157 | 57 | 431.3 |
| 2 | `100385` | **171** | 185 | -14 | 157 | 57 | 480.3 |
| 3 | `100121` | **174** | 187 | -13 | 159 | 59 | 479.3 |
| 4 | `100229` | **175** | 188 | -13 | 159 | 59 | 472.5 |
| 5 | `100399` | **175** | 181 | -6 | 158 | 58 | 495.9 |
| 6 | `100148` | **176** | 188 | -12 | 159 | 59 | 495.6 |
| 7 | `100166` | **176** | 183 | -7 | 159 | 59 | 480.2 |
| 8 | `100223` | **176** | 180 | -4 | 160 | 60 | 490.9 |
| 9 | `100297` | **176** | 192 | -16 | 159 | 59 | 528.9 |
| 10 | `100314` | **176** | 179 | -3 | 159 | 59 | 502.6 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `22570.1s` (`6.27 hr`)
- **Throughput**: **`67.8 games/hr`** (`53.1s / game`)
- **Remaining**: to `100`: 0 games (~0.0h) | to `500`: 25 games (~0.37h) | to `1000`: 525 games (~7.74h) | to `5000`: 4525 games (~66.75h)
