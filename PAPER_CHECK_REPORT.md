> Historical record through E4. For the active ACL draft see [the current evidence and editorial review](REVIEW_ACL_2027.md) and [the research decision](../paper-brainstorm/p2/DECISION.md).

# P2 working draft review · 21 December 2026

## Scope and evidence

The main file is main.tex. The local Zhuang Liu Lab writing, figure and paper-checking guides informed the review. The pass covered the argument, evidence, numerical consistency, generated visuals, build and page layout. It does not establish publication priority or independently authenticate every reference.

## Checks

- Rebuilt figures and tables twice and checked binary equality against a fresh build. All 17 rendered pages were inspected for layout. Figure 4 uses direct values, matched axes and different markers for development and oracle cutoffs. The paired chart also distinguishes cutoff rules by marker shape. Figures 1 and 2 use illustrative scores. Figure 3 separates the finite construction from individual evaluation seeds. The two previous main figures appear as Figures 5 and 6.
- Replayed 31 original runs and the 21 follow-up evaluations with the three archive audit scripts. Reproduced the paired replay, violation table and length analysis, matching all five frozen CSVs. Section 4 uses 2,000 paired draws. The original source default in the appendix remains 1,000.
- The manuscript compiles without unresolved labels or citations, overfull boxes or duplicate definitions. The Tectonic log includes underfull boxes and a decoding warning in lineno.sty. The line numbering is visible. No Type 3 fonts were reported.
- The new related work comparison cites Zhu et al. on multiple-instance AUC. The cutoff-selection appendix uses the one-sample concentration result summarized by Wei and Dudley. Existing unpublished and anonymous manuscripts remain identified as such.

## Outstanding review items

| Search in draft | Status and action |
|---|---|
| “Isolating aggregation” | Planned. Replace with measured results only after matching training settings. |
| “Independent evaluation” | Planned. Freeze an independent cohort and the decision rule before testing. |
| “Remaining diagnostics” | Planned. Check difficulty, gradient shares and sensitivity to the development sample. |
| “Sharpness” | The proof concerns the violation bound. Complete the priority check in T4 before claiming novelty. |
| “Original run-level results” | Dense archival tables occupy the final pages. Review readability at the chosen venue size. |
| “Anonymous” | Recheck reference metadata, anonymity and venue requirements before release. |

This is a working manuscript. Keep planned tests visibly separated from findings until the corresponding records in EXPERIMENTS.md are complete.

## RQ revision · 23 December 2026

The new results supersede the earlier planned Balanced comparison. The review used the writing, figure and AI paper-checking guides for the revised argument and tables. The revised draft explicitly separates fixed-score theory, absolute score shifts, default classifier decisions and development selection. E2 results use fresh matched runs. The MR-GSM8K paper metadata were checked against arXiv 2312.17080. The transfer sample excludes partial cohorts. See EXPERIMENTS.md for outstanding checks. This targeted revision does not certify literature priority or reverify every reference in the older draft.

## E3 revision · 24 December 2026

Verified 338 evaluation records, paired contrasts, locked primary choice, prefix decisions and marginal bounds. The two new tables separate the external test and synthetic continuation task from post hoc oracle analysis. The finite check in p2/analysis/test_pairing.py covers ties and empty prefixes. The observed numerical prefix discrepancies and uncertain external result are retained. Publication priority and the mechanism behind seed sensitivity remain open.
