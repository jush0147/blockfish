# Champion Mass Legal 100L Simulation Summary (N=25 / 5000)

- **Model**: `models/polaris195_m5005_resnet_c48b4_u.pt` (`fp16 --fast`, `H=8 W=16 B=28 K=56 CVaR=25 α=80% PIMC_ENDGAME=0 PIMC_NESTED_G=0`)
- **Baseline**: BC-4 `bc4-mass-legal-m5005` (`939cb506`, official seeds `100001..=105000`)
- **Valid Unique Seeds**: `25` (Completed: `25`, Topouts: `0`, Duplicates removed: `0`)

## 1. Champion Distribution
| Metric | Champion | BC-4 (Paired) |
|---|---:|---:|
| Mean | **187.20** | 185.68 |
| Median (P50) | 187.0 | 185.0 |
| Std | 5.36 | 5.23 |
| Min (PB) / Max | **177** / 198 | 176 / 196 |
| P1 / P5 / P10 | 177.0 / 177.6 / 180.8 | 176.2 / 177.2 / 178.8 |

## 2. Threshold Counts & Rates
| Threshold | Champion Count | Champion Rate | BC-4 Paired Count | BC-4 Paired Rate |
|---|---:|---:|---:|---:|
| `<= 180` | 3 | 12.00% | 4 | 16.00% |
| `<= 175` | 0 | 0.00% | 0 | 0.00% |
| `<= 170` | 0 | 0.00% | 0 | 0.00% |
| `<= 168` | 0 | 0.00% | 0 | 0.00% |
| `<= 165` | 0 | 0.00% | 0 | 0.00% |
| `<= 162` | 0 | 0.00% | 0 | 0.00% |
| `<= 161` | 0 | 0.00% | 0 | 0.00% |

## 3. Paired Comparison vs BC-4 (Same 25 Seeds)
- **Mean Diff (`Champ - BC4`)**: **`+1.52 ± 1.13`** (95% CI: `[-0.69, +3.73]`)
- **W / T / L**: **`9` W (36.0%)** / `1` T (4.0%) / `15` L (60.0%)
- **Diff Quantiles**: Min `-9` | P10 `-6.0` | P25 `-3.0` | Median `+1.0` | P75 `+6.0` | P90 `+8.0` | Max `+10` (Std `5.65`)
- **Diff Histogram**: `<= -15`: 0 | `-14..-10`: 0 | `-9..-5`: 4 | `-4..-1`: 5 | `0 (tie)`: 1 | `+1..+4`: 6 | `+5..+9`: 8 | `>= +10`: 1

## 4. Top 10 Best Champion Games
| Rank | Seed | Champ | BC-4 | Diff | Lines | NDS | Time (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `100010` | **177** | 185 | -8 | 160 | 60 | 491.5 |
| 2 | `100012` | **177** | 177 | +0 | 159 | 59 | 487.1 |
| 3 | `100016` | **180** | 183 | -3 | 161 | 61 | 497.9 |
| 4 | `100018` | **182** | 188 | -6 | 162 | 62 | 545.8 |
| 5 | `100021` | **182** | 191 | -9 | 162 | 62 | 500.7 |
| 6 | `100024` | **182** | 188 | -6 | 162 | 62 | 480.4 |
| 7 | `100013` | **185** | 176 | +9 | 162 | 62 | 594.7 |
| 8 | `100014` | **185** | 184 | +1 | 163 | 63 | 519.3 |
| 9 | `100017` | **186** | 178 | +8 | 163 | 63 | 524.4 |
| 10 | `100023` | **186** | 184 | +2 | 163 | 63 | 472.7 |

## 5. Compute Throughput & Remaining Estimates
- **Total Wall Time**: `1333.0s` (`0.37 hr`)
- **Throughput**: **`67.5 games/hr`** (`53.3s / game`)
- **Remaining**: to `100`: 75 games (~1.11h) | to `500`: 475 games (~7.04h) | to `1000`: 975 games (~14.44h) | to `5000`: 4975 games (~73.69h)
