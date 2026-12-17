# Pilot 2B (P2-B) Meta-Discrepancy Router vs. P1 Raw-PRM Router Report

## Automatic Gate Verdict: **`KILL_ROUTER_ONLY_BRANCH`**

- At 25.8% initial routed steps (25.8% total calls): P1 Raw-PRM Router Exact=73.2%, @SolF1=82.3 -> Proposed Meta-Discrepancy (router-only replay) Exact=72.8% (-0.5 pp), @SolF1=81.6 (-0.7 pp).
- Asymmetric confirmation scores were unavailable. The automatic script gate applies to this router-only replay.
- The script gate uses gains and step-call rates. The research-program gate also requires absolute recall, @SolF1 and measured generation-token targets for the complete method.

Test coverage includes 500 solutions. Intervals use 2000 test problem-cluster draws with the dev-fitted router and threshold held fixed.
Generation token fractions count recorded output tokens relative to full Written Check replay. Gate recall measures selection of the true first-error step before sequential stopping.

| Nominal gate | Method | Gen calls % | Gen tokens % | Gate recall % | Exact % | CleanAcc % | @SolF1 |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 20% | Raw-PRM router | 20.9 [19.0, 23.0] | 34.4 [30.1, 39.3] | 80.2 [76.3, 84.2] | 69.2 [64.8, 73.9] | 96.0 [91.6, 99.1] | 80.5 [76.9, 83.9] |
| 20% | Meta-discrepancy router | 21.7 [19.9, 23.7] | 34.6 [30.4, 39.3] | 80.2 [76.4, 84.4] | 69.5 [65.0, 74.1] | 95.0 [90.2, 99.0] | 80.3 [76.7, 83.5] |
| 25% | Raw-PRM router | 26.2 [23.9, 28.5] | 40.9 [36.5, 45.7] | 87.5 [84.1, 90.9] | 73.2 [68.9, 77.6] | 94.0 [88.9, 98.1] | 82.3 [78.8, 85.5] |
| 25% | Meta-discrepancy router | 25.8 [23.8, 27.9] | 40.2 [35.9, 45.0] | 87.2 [84.1, 90.6] | 72.8 [68.5, 77.2] | 93.0 [87.8, 97.8] | 81.6 [78.1, 84.9] |
| 30% | Raw-PRM router | 30.8 [28.1, 33.6] | 45.9 [41.3, 50.8] | 90.5 [87.4, 93.5] | 75.0 [70.7, 79.3] | 94.0 [88.9, 98.1] | 83.4 [80.0, 86.6] |
| 30% | Meta-discrepancy router | 29.5 [27.3, 31.8] | 44.0 [39.6, 49.1] | 90.8 [87.8, 93.5] | 75.0 [70.6, 79.2] | 93.0 [87.8, 97.8] | 83.0 [79.5, 86.2] |
