# Champion Mass Legal 100L Simulation Summary (N=300 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `300` (Completed: `300`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.41** | 186.90 |
| Median (P50) | 186.0 | 187.0 |
| Std | 5.33 | 5.70 |
| Min (PB) / Max | **174** / 202 | 172 / 204 |
| P1 / P5 / P10 | 176.0 / 177.0 / 179.9 | 173.0 / 177.0 / 180.0 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 41 | 13.67% | 40 | 13.33% |
| `<= 175` | 2 | 0.67% | 7 | 2.33% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 300 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-0.49 ± 0.37`** (95% CI: `[-1.21, +0.23]`)
- **W / T / L**: **`151` W (50.3%)** / `24` T (8.0%) / `125` L (41.7%)
- **Diff Quantiles**: Min `-18` | P10 `-9.0` | P25 `-5.0` | Median `-1.0` | P75 `+4.0` | P90 `+8.0` | Max `+22` (Std `6.35`)
- **Diff Histogram**: `<= -15`: 5 | `-14..-10`: 20 | `-9..-5`: 52 | `-4..-1`: 74 | `0 (tie)`: 24 | `+1..+4`: 59 | `+5..+9`: 49 | `>= +10`: 17

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100121` | **174** | 187 | -13 | 159 | 59 | 479.3 |
| 2 | `100229` | **175** | 188 | -13 | 159 | 59 | 472.5 |
| 3 | `100148` | **176** | 188 | -12 | 159 | 59 | 495.6 |
| 4 | `100166` | **176** | 183 | -7 | 159 | 59 | 480.2 |
| 5 | `100223` | **176** | 180 | -4 | 160 | 60 | 490.9 |
| 6 | `100297` | **176** | 192 | -16 | 159 | 59 | 528.9 |
| 7 | `100010` | **177** | 185 | -8 | 160 | 60 | 491.5 |
| 8 | `100012` | **177** | 177 | +0 | 159 | 59 | 487.1 |
| 9 | `100040` | **177** | 182 | -5 | 159 | 59 | 484.2 |
| 10 | `100066` | **177** | 172 | +5 | 159 | 59 | 456.5 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `13298.9s` (`3.69 hr`)
- **Throughput**: **`67.7 games/hr`** (`53.2s / game`)
- **Remaining**: to `100`: 0 games (~0.0h) | to `500`: 200 games (~2.96h) | to `1000`: 700 games (~10.34h) | to `5000`: 4700 games (~69.45h)
