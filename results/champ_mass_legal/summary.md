# Champion Mass Legal 100L Simulation Summary (N=200 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `200` (Completed: `200`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.53** | 186.82 |
| Median (P50) | 186.0 | 187.0 |
| Std | 5.12 | 5.70 |
| Min (PB) / Max | **174** / 202 | 172 / 202 |
| P1 / P5 / P10 | 176.0 / 177.9 / 180.0 | 173.0 / 177.0 / 179.9 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 24 | 12.00% | 29 | 14.50% |
| `<= 175` | 1 | 0.50% | 5 | 2.50% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 200 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-0.29 ± 0.44`** (95% CI: `[-1.16, +0.58]`)
- **W / T / L**: **`101` W (50.5%)** / `12` T (6.0%) / `87` L (43.5%)
- **Diff Quantiles**: Min `-18` | P10 `-8.0` | P25 `-5.0` | Median `-1.0` | P75 `+4.2` | P90 `+8.0` | Max `+15` (Std `6.29`)
- **Diff Histogram**: `<= -15`: 1 | `-14..-10`: 14 | `-9..-5`: 39 | `-4..-1`: 47 | `0 (tie)`: 12 | `+1..+4`: 37 | `+5..+9`: 37 | `>= +10`: 13

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100121` | **174** | 187 | -13 | 159 | 59 | 479.3 |
| 2 | `100148` | **176** | 188 | -12 | 159 | 59 | 495.6 |
| 3 | `100166` | **176** | 183 | -7 | 159 | 59 | 480.2 |
| 4 | `100010` | **177** | 185 | -8 | 160 | 60 | 491.5 |
| 5 | `100012` | **177** | 177 | +0 | 159 | 59 | 487.1 |
| 6 | `100040` | **177** | 182 | -5 | 159 | 59 | 484.2 |
| 7 | `100066` | **177** | 172 | +5 | 159 | 59 | 456.5 |
| 8 | `100103` | **177** | 175 | +2 | 160 | 60 | 502.7 |
| 9 | `100127` | **177** | 173 | +4 | 160 | 60 | 487.8 |
| 10 | `100155` | **177** | 180 | -3 | 160 | 60 | 504.4 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `7964.1s` (`2.21 hr`)
- **Throughput**: **`67.8 games/hr`** (`53.1s / game`)
- **Remaining**: to `100`: 0 games (~0.0h) | to `500`: 300 games (~4.42h) | to `1000`: 800 games (~11.8h) | to `5000`: 4800 games (~70.79h)
