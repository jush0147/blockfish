# Champion Mass Legal 100L Simulation Summary (N=375 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `375` (Completed: `375`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.38** | 187.02 |
| Median (P50) | 186.0 | 187.0 |
| Std | 5.24 | 5.49 |
| Min (PB) / Max | **174** / 202 | 172 / 204 |
| P1 / P5 / P10 | 176.0 / 177.0 / 180.0 | 174.5 / 178.0 / 180.0 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 48 | 12.80% | 45 | 12.00% |
| `<= 175` | 2 | 0.53% | 8 | 2.13% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 375 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-0.64 ± 0.32`** (95% CI: `[-1.26, -0.02]`)
- **W / T / L**: **`189` W (50.4%)** / `32` T (8.5%) / `154` L (41.1%)
- **Diff Quantiles**: Min `-18` | P10 `-8.0` | P25 `-5.0` | Median `-1.0` | P75 `+3.5` | P90 `+7.0` | Max `+22` (Std `6.16`)
- **Diff Histogram**: `<= -15`: 6 | `-14..-10`: 24 | `-9..-5`: 70 | `-4..-1`: 89 | `0 (tie)`: 32 | `+1..+4`: 76 | `+5..+9`: 61 | `>= +10`: 17

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100121` | **174** | 187 | -13 | 159 | 59 | 479.3 |
| 2 | `100229` | **175** | 188 | -13 | 159 | 59 | 472.5 |
| 3 | `100148` | **176** | 188 | -12 | 159 | 59 | 495.6 |
| 4 | `100166` | **176** | 183 | -7 | 159 | 59 | 480.2 |
| 5 | `100223` | **176** | 180 | -4 | 160 | 60 | 490.9 |
| 6 | `100297` | **176** | 192 | -16 | 159 | 59 | 528.9 |
| 7 | `100314` | **176** | 179 | -3 | 159 | 59 | 502.6 |
| 8 | `100341` | **176** | 181 | -5 | 160 | 60 | 475.0 |
| 9 | `100010` | **177** | 185 | -8 | 160 | 60 | 491.5 |
| 10 | `100012` | **177** | 177 | +0 | 159 | 59 | 487.1 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `17268.8s` (`4.80 hr`)
- **Throughput**: **`67.8 games/hr`** (`53.1s / game`)
- **Remaining**: to `100`: 0 games (~0.0h) | to `500`: 125 games (~1.84h) | to `1000`: 625 games (~9.22h) | to `5000`: 4625 games (~68.26h)
