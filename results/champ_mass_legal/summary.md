# Champion Mass Legal 100L Simulation Summary (N=75 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `75` (Completed: `75`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **186.52** | 186.96 |
| Median (P50) | 187.0 | 187.0 |
| Std | 4.79 | 5.19 |
| Min (PB) / Max | **177** / 198 | 172 / 201 |
| P1 / P5 / P10 | 177.0 / 178.4 / 181.0 | 175.0 / 178.0 / 181.0 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 7 | 9.33% | 6 | 8.00% |
| `<= 175` | 0 | 0.00% | 1 | 1.33% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 75 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`-0.44 ± 0.73`** (95% CI: `[-1.88, +1.00]`)
- **W / T / L**: **`38` W (50.7%)** / `7` T (9.3%) / `30` L (40.0%)
- **Diff Quantiles**: Min `-18` | P10 `-8.0` | P25 `-5.0` | Median `-1.0` | P75 `+3.5` | P90 `+8.0` | Max `+15` (Std `6.35`)
- **Diff Histogram**: `<= -15`: 1 | `-14..-10`: 5 | `-9..-5`: 14 | `-4..-1`: 18 | `0 (tie)`: 7 | `+1..+4`: 13 | `+5..+9`: 13 | `>= +10`: 4

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100010` | **177** | 185 | -8 | 160 | 60 | 491.5 |
| 2 | `100012` | **177** | 177 | +0 | 159 | 59 | 487.1 |
| 3 | `100040` | **177** | 182 | -5 | 159 | 59 | 484.2 |
| 4 | `100066` | **177** | 172 | +5 | 159 | 59 | 456.5 |
| 5 | `100050` | **179** | 191 | -12 | 161 | 61 | 342.8 |
| 6 | `100016` | **180** | 183 | -3 | 161 | 61 | 497.9 |
| 7 | `100041` | **180** | 191 | -11 | 161 | 61 | 527.8 |
| 8 | `100026` | **181** | 181 | +0 | 162 | 62 | 489.4 |
| 9 | `100029` | **181** | 189 | -8 | 161 | 61 | 485.9 |
| 10 | `100056` | **181** | 194 | -13 | 161 | 61 | 448.0 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `1325.2s` (`0.37 hr`)
- **Throughput**: **`67.9 games/hr`** (`53.0s / game`)
- **Remaining**: to `100`: 25 games (~0.37h) | to `500`: 425 games (~6.26h) | to `1000`: 925 games (~13.62h) | to `5000`: 4925 games (~72.52h)
