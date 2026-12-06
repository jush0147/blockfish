# Champion Mass Legal 100L Simulation Summary (N=250 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `250` (Completed: `250`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.35** | 186.90 |
| Median (P50) | 186.0 | 187.0 |
| Std | 5.32 | 5.89 |
| Min (PB) / Max | **174** / 202 | 172 / 204 |
| P1 / P5 / P10 | 176.0 / 177.0 / 179.0 | 173.0 / 177.0 / 180.0 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 35 | 14.00% | 35 | 14.00% |
| `<= 175` | 2 | 0.80% | 7 | 2.80% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 250 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-0.55 ± 0.41`** (95% CI: `[-1.36, +0.25]`)
- **W / T / L**: **`131` W (52.4%)** / `19` T (7.6%) / `100` L (40.0%)
- **Diff Quantiles**: Min `-18` | P10 `-9.0` | P25 `-5.0` | Median `-1.0` | P75 `+4.0` | P90 `+8.0` | Max `+22` (Std `6.48`)
- **Diff Histogram**: `<= -15`: 3 | `-14..-10`: 18 | `-9..-5`: 47 | `-4..-1`: 63 | `0 (tie)`: 19 | `+1..+4`: 42 | `+5..+9`: 42 | `>= +10`: 16

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100121` | **174** | 187 | -13 | 159 | 59 | 479.3 |
| 2 | `100229` | **175** | 188 | -13 | 159 | 59 | 472.5 |
| 3 | `100148` | **176** | 188 | -12 | 159 | 59 | 495.6 |
| 4 | `100166` | **176** | 183 | -7 | 159 | 59 | 480.2 |
| 5 | `100223` | **176** | 180 | -4 | 160 | 60 | 490.9 |
| 6 | `100010` | **177** | 185 | -8 | 160 | 60 | 491.5 |
| 7 | `100012` | **177** | 177 | +0 | 159 | 59 | 487.1 |
| 8 | `100040` | **177** | 182 | -5 | 159 | 59 | 484.2 |
| 9 | `100066` | **177** | 172 | +5 | 159 | 59 | 456.5 |
| 10 | `100103` | **177** | 175 | +2 | 160 | 60 | 502.7 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `10637.8s` (`2.95 hr`)
- **Throughput**: **`67.7 games/hr`** (`53.2s / game`)
- **Remaining**: to `100`: 0 games (~0.0h) | to `500`: 250 games (~3.69h) | to `1000`: 750 games (~11.08h) | to `5000`: 4750 games (~70.18h)
