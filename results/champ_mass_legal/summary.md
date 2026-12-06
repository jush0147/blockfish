# Champion Mass Legal 100L Simulation Summary (N=50 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `50` (Completed: `50`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.56** | 186.62 |
| Median (P50) | 186.5 | 186.5 |
| Std | 5.10 | 4.99 |
| Min (PB) / Max | **177** / 198 | 176 / 197 |
| P1 / P5 / P10 | 177.0 / 177.9 / 180.0 | 176.5 / 178.0 / 180.9 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 6 | 12.00% | 5 | 10.00% |
| `<= 175` | 0 | 0.00% | 0 | 0.00% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 50 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-0.06 ± 0.85`** (95% CI: `[-1.73, +1.61]`)
- **W / T / L**: **`23` W (46.0%)** / `5` T (10.0%) / `22` L (44.0%)
- **Diff Quantiles**: Min `-12` | P10 `-8.0` | P25 `-4.8` | Median `+0.0` | P75 `+4.8` | P90 `+8.0` | Max `+12` (Std `6.02`)
- **Diff Histogram**: `<= -15`: 0 | `-14..-10`: 3 | `-9..-5`: 10 | `-4..-1`: 10 | `0 (tie)`: 5 | `+1..+4`: 9 | `+5..+9`: 11 | `>= +10`: 2

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100010` | **177** | 185 | -8 | 160 | 60 | 491.5 |
| 2 | `100012` | **177** | 177 | +0 | 159 | 59 | 487.1 |
| 3 | `100040` | **177** | 182 | -5 | 159 | 59 | 484.2 |
| 4 | `100050` | **179** | 191 | -12 | 161 | 61 | 342.8 |
| 5 | `100016` | **180** | 183 | -3 | 161 | 61 | 497.9 |
| 6 | `100041` | **180** | 191 | -11 | 161 | 61 | 527.8 |
| 7 | `100026` | **181** | 181 | +0 | 162 | 62 | 489.4 |
| 8 | `100029` | **181** | 189 | -8 | 161 | 61 | 485.9 |
| 9 | `100018` | **182** | 188 | -6 | 162 | 62 | 545.8 |
| 10 | `100021` | **182** | 191 | -9 | 162 | 62 | 500.7 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `2188.6s` (`0.61 hr`)
- **Throughput**: **`82.2 games/hr`** (`43.8s / game`)
- **Remaining**: to `100`: 50 games (~0.61h) | to `500`: 450 games (~5.47h) | to `1000`: 950 games (~11.55h) | to `5000`: 4950 games (~60.19h)
