# Pilot 1 (P2-A) Quantitative Evaluation & Go/Pivot/Kill Decision Report

## Automatic Gate Verdict: **`KILL_OR_PIVOT_TO_P2B`**

- Reference Fixation check: C1 Alt-Valid FPR = 22.0% -> Raw w-GS C2 = 19.0% -> C4_invariant_oracle = 21.0% (reduction vs C2 = -2.0 pp).
- Error Localization gain on Hard+Consistent slices: C4_invariant_oracle vs C1 = +4.0 pp (Blind C3 vs Unmasked-2Stage-Control margin = +3.5 pp).
- Signal below Core A* threshold (<8 pp gain on Hard+Consistent errors or <4 pp over unmasked length control). Activate Backup Direction P2-B (`pilot2_margin_router`).
- Localization and calibration intervals resample dev and test by problem and refit the dev threshold in each draw. Probe intervals resample test problems with fixed out-of-fold predictions from problem-grouped cross-validation.

## Main Table (Dev-Selected `@SolF1` Operating Point + P1 Tier Decomposition + Controlled Slices)

| Condition | @SolF1 (95% CI) | Exact Err | CleanAcc | T1 (Ord) | T2 (Disp) | T2/Feas | Slice2 Consistent Acc | Slice3 Alt-Valid FPR ↓ | Pre-Verdict Probe AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `C1_p1_written` | **63.3** [55.0, 68.5] | 51.0% | 83.5% | 22.5 | 24.5 | 31.6% | 83.0% | 22.0% | 91.0% |
| `C2_raw_w_gs` | **65.7** [58.1, 70.5] | 53.0% | 86.5% | 16.5 | 27.5 | 32.9% | 77.0% | 19.0% | 95.2% |
| `C3_blind_premise` | **65.5** [58.5, 70.5] | 53.5% | 84.5% | 18.5 | 27.0 | 33.1% | 72.0% | 20.0% | 97.3% |
| `C3_unmasked_control` | **62.0** [56.1, 67.7] | 50.0% | 81.5% | 21.0 | 24.5 | 31.0% | 72.0% | 24.0% | 97.8% |
| `C4_invariant_oracle` | **65.8** [59.0, 71.2] | 55.0% | 82.0% | 17.0 | 27.0 | 32.5% | 75.0% | 21.0% | 98.8% |

### `C1_p1_written`

Dev cutoff `0.125033`.
Test generations reached the token cap on 487/2052 verdict calls and 0/0 stage-1 calls. Forced Verdict prefixes occurred on 478 calls.

| Metric | Estimate | 95% CI |
| :--- | ---: | :---: |
| Exact | 51.0 | [39.6, 57.9] |
| CleanAcc | 83.5 | [77.9, 92.5] |
| Feas | 77.5 | [71.7, 83.1] |
| BestG | 53.0 | [47.6, 60.8] |
| T1 | 22.5 | [16.9, 28.3] |
| T2 | 24.5 | [17.6, 28.7] |
| T2/Feas | 31.6 | [23.0, 36.7] |
| T3 | 2.0 | [1.0, 14.3] |
| Clean TO | 0.0 | [0.0, 2.3] |
| Cal. err. | 2.0 | [0.0, 14.0] |
| Valid-prefix step AUROC | 92.4 | [90.4, 94.3] |
| Slice 1 Exact | 19.0 | [11.7, 28.2] |
| Slice 2 Exact | 83.0 | [58.7, 89.5] |
| Slice 3 FPR | 22.0 | [10.8, 30.2] |
| Slice 4 FPR | 11.0 | [2.8, 18.6] |
| Slices 1+2 Exact | 51.0 | [39.6, 57.9] |
| Pre-verdict probe AUROC | 91.0 | [88.7, 93.0] |

### `C2_raw_w_gs`

Dev cutoff `3.1253015`.
Test generations reached the token cap on 381/2052 verdict calls and 0/0 stage-1 calls. Forced Verdict prefixes occurred on 372 calls.

| Metric | Estimate | 95% CI |
| :--- | ---: | :---: |
| Exact | 53.0 | [43.3, 59.6] |
| CleanAcc | 86.5 | [79.0, 91.8] |
| Feas | 83.5 | [77.7, 88.2] |
| BestG | 56.0 | [50.2, 63.5] |
| T1 | 16.5 | [11.8, 22.3] |
| T2 | 27.5 | [20.4, 32.3] |
| T2/Feas | 32.9 | [24.7, 38.5] |
| T3 | 3.0 | [0.5, 12.7] |
| Clean TO | 0.0 | [0.0, 3.1] |
| Cal. err. | 3.0 | [0.0, 12.2] |
| Valid-prefix step AUROC | 94.0 | [92.2, 95.5] |
| Slice 1 Exact | 29.0 | [18.1, 37.0] |
| Slice 2 Exact | 77.0 | [62.5, 87.1] |
| Slice 3 FPR | 19.0 | [10.7, 31.2] |
| Slice 4 FPR | 8.0 | [3.1, 14.6] |
| Slices 1+2 Exact | 53.0 | [43.3, 59.6] |
| Pre-verdict probe AUROC | 95.2 | [93.7, 96.6] |

### `C3_blind_premise`

Dev cutoff `7.437632`.
Test generations reached the token cap on 27/2052 verdict calls and 882/2052 stage-1 calls. Forced Verdict prefixes occurred on 27 calls.

| Metric | Estimate | 95% CI |
| :--- | ---: | :---: |
| Exact | 53.5 | [45.7, 60.1] |
| CleanAcc | 84.5 | [73.2, 90.1] |
| Feas | 81.5 | [76.1, 86.8] |
| BestG | 54.5 | [49.8, 62.7] |
| T1 | 18.5 | [13.2, 23.9] |
| T2 | 27.0 | [19.8, 31.0] |
| T2/Feas | 33.1 | [24.7, 37.4] |
| T3 | 1.0 | [0.0, 8.2] |
| Clean TO | 0.0 | [0.0, 4.4] |
| Cal. err. | 1.0 | [-0.5, 7.2] |
| Valid-prefix step AUROC | 88.4 | [85.3, 91.1] |
| Slice 1 Exact | 35.0 | [24.7, 44.4] |
| Slice 2 Exact | 72.0 | [61.0, 80.6] |
| Slice 3 FPR | 20.0 | [11.5, 35.6] |
| Slice 4 FPR | 11.0 | [5.3, 22.3] |
| Slices 1+2 Exact | 53.5 | [45.7, 60.1] |
| Pre-verdict probe AUROC | 97.3 | [96.1, 98.3] |

### `C3_unmasked_control`

Dev cutoff `7.625259`.
Test generations reached the token cap on 29/2052 verdict calls and 1934/2052 stage-1 calls. Forced Verdict prefixes occurred on 29 calls.

| Metric | Estimate | 95% CI |
| :--- | ---: | :---: |
| Exact | 50.0 | [43.1, 57.2] |
| CleanAcc | 81.5 | [75.8, 87.9] |
| Feas | 79.0 | [73.1, 84.7] |
| BestG | 54.5 | [49.0, 61.9] |
| T1 | 21.0 | [15.4, 26.9] |
| T2 | 24.5 | [18.0, 28.8] |
| T2/Feas | 31.0 | [23.2, 36.1] |
| T3 | 4.5 | [1.6, 10.7] |
| Clean TO | 2.5 | [0.0, 7.1] |
| Cal. err. | 2.0 | [0.0, 7.9] |
| Valid-prefix step AUROC | 91.3 | [89.0, 93.5] |
| Slice 1 Exact | 28.0 | [19.1, 37.9] |
| Slice 2 Exact | 72.0 | [62.5, 81.1] |
| Slice 3 FPR | 24.0 | [14.6, 33.0] |
| Slice 4 FPR | 13.0 | [6.3, 19.8] |
| Slices 1+2 Exact | 50.0 | [43.1, 57.2] |
| Pre-verdict probe AUROC | 97.8 | [97.2, 98.4] |

### `C4_invariant_oracle`

Dev cutoff `4.3126055`.
Test generations reached the token cap on 28/2052 verdict calls and 882/2052 stage-1 calls. Forced Verdict prefixes occurred on 28 calls.

| Metric | Estimate | 95% CI |
| :--- | ---: | :---: |
| Exact | 55.0 | [47.6, 61.9] |
| CleanAcc | 82.0 | [71.0, 88.3] |
| Feas | 83.0 | [77.8, 88.2] |
| BestG | 56.0 | [51.3, 63.8] |
| T1 | 17.0 | [11.8, 22.3] |
| T2 | 27.0 | [19.9, 31.0] |
| T2/Feas | 32.5 | [24.3, 37.2] |
| T3 | 1.0 | [0.0, 6.9] |
| Clean TO | 0.0 | [0.0, 3.8] |
| Cal. err. | 1.0 | [-1.0, 6.5] |
| Valid-prefix step AUROC | 89.2 | [86.4, 91.8] |
| Slice 1 Exact | 35.0 | [25.0, 47.7] |
| Slice 2 Exact | 75.0 | [63.8, 82.3] |
| Slice 3 FPR | 21.0 | [12.7, 35.1] |
| Slice 4 FPR | 15.0 | [6.8, 25.6] |
| Slices 1+2 Exact | 55.0 | [47.6, 61.9] |
| Pre-verdict probe AUROC | 98.8 | [98.3, 99.1] |
