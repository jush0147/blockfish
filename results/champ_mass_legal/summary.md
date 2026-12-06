# Champion Mass Legal 100L Simulation Summary (N=100 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `100` (Completed: `100`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.24** | 186.97 |
| Median (P50) | 186.0 | 187.0 |
| Std | 4.99 | 5.51 |
| Min (PB) / Max | **177** / 198 | 172 / 201 |
| P1 / P5 / P10 | 177.0 / 178.0 / 180.0 | 172.0 / 177.0 / 180.9 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 12 | 12.00% | 10 | 10.00% |
| `<= 175` | 0 | 0.00% | 2 | 2.00% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 100 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-0.73 ± 0.65`** (95% CI: `[-2.01, +0.55]`)
- **W / T / L**: **`53` W (53.0%)** / `7` T (7.0%) / `40` L (40.0%)
- **Diff Quantiles**: Min `-18` | P10 `-9.1` | P25 `-5.0` | Median `-1.0` | P75 `+4.0` | P90 `+8.0` | Max `+15` (Std `6.53`)
- **Diff Histogram**: `<= -15`: 1 | `-14..-10`: 9 | `-9..-5`: 21 | `-4..-1`: 22 | `0 (tie)`: 7 | `+1..+4`: 16 | `+5..+9`: 18 | `>= +10`: 6

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100010` | **177** | 185 | -8 | 160 | 60 | 491.5 |
| 2 | `100012` | **177** | 177 | +0 | 159 | 59 | 487.1 |
| 3 | `100040` | **177** | 182 | -5 | 159 | 59 | 484.2 |
| 4 | `100066` | **177** | 172 | +5 | 159 | 59 | 456.5 |
| 5 | `100076` | **178** | 176 | +2 | 160 | 60 | 489.5 |
| 6 | `100096` | **178** | 182 | -4 | 160 | 60 | 509.2 |
| 7 | `100097` | **178** | 185 | -7 | 160 | 60 | 490.9 |
| 8 | `100050` | **179** | 191 | -12 | 161 | 61 | 342.8 |
| 9 | `100085` | **179** | 187 | -8 | 161 | 61 | 523.6 |
| 10 | `100016` | **180** | 183 | -3 | 161 | 61 | 497.9 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `2585.1s` (`0.72 hr`)
- **Throughput**: **`69.6 games/hr`** (`51.7s / game`)
- **Remaining**: to `100`: 0 games (~0.0h) | to `500`: 400 games (~5.74h) | to `1000`: 900 games (~12.93h) | to `5000`: 4900 games (~70.37h)
