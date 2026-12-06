# Champion Mass Legal 100L Simulation Summary (N=450 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `450` (Completed: `450`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.22** | 187.14 |
| Median (P50) | 186.0 | 187.0 |
| Std | 5.18 | 5.45 |
| Min (PB) / Max | **171** / 202 | 172 / 204 |
| P1 / P5 / P10 | 176.0 / 177.0 / 179.9 | 175.0 / 178.0 / 180.0 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 59 | 13.11% | 52 | 11.56% |
| `<= 175` | 4 | 0.89% | 8 | 1.78% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 450 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-0.92 ± 0.30`** (95% CI: `[-1.50, -0.34]`)
- **W / T / L**: **`232` W (51.6%)** / `33` T (7.3%) / `185` L (41.1%)
- **Diff Quantiles**: Min `-18` | P10 `-9.0` | P25 `-5.0` | Median `-1.0` | P75 `+3.0` | P90 `+7.0` | Max `+22` (Std `6.29`)
- **Diff Histogram**: `<= -15`: 8 | `-14..-10`: 35 | `-9..-5`: 86 | `-4..-1`: 103 | `0 (tie)`: 33 | `+1..+4`: 97 | `+5..+9`: 70 | `>= +10`: 18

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
- **Total Wall Time**: `21279.7s` (`5.91 hr`)
- **Throughput**: **`67.7 games/hr`** (`53.2s / game`)
- **Remaining**: to `100`: 0 games (~0.0h) | to `500`: 50 games (~0.74h) | to `1000`: 550 games (~8.13h) | to `5000`: 4550 games (~67.24h)
