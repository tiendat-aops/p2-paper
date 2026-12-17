# Claim review before drafting

Primary outcome is pooled SolF1 at a separately fitted development threshold. Inspect unrounded results before comparing. PB denotes ProcessBench after excluding development problems.

|Question and finding|Evidence to inspect|Control|Limit or counterexample|
|---|---|---|---|
|Does better ordering suffice? L4 reduces T1 but increases T2 and T3.|losses, decomposition, run ledger|L1 at matched size and seed|Mean PB F1 falls on Qwen3.5. Seed 42 reverses F1. L4 changes the BCE coefficient too.|
|Which objective gives the highest replicated PB mean? L6.|losses, ledger, RAWP|L1, L3, L4 paired by seed|L2 and L5 have one seed. L6 beats L1 in F1 but sometimes loses Exact. No paired test.|
|Does pooled AUROC select the same objective? Rankings reverse on PB and PRM800K.|losses and PRM ledger|L3 vs L6, same seeds|Mean only. No matched generative comparison.|
|Does the clean margin help? L6 improves F1 and lowers T3.|ledger|L5 at seed 42|Pair weights change. L5 still uses clean BCE.|
|Does L6 remove dispersion? Conditional reduction misses the program target.|losses, families and scaling|L1 vs L6|Conditional dispersion increases on both transfer models. Feasible populations change.|
|Is scaling sufficient? Residual dispersion remains.|scaling and ledger|fixed seed, same family|Training sizes count solutions. The plotted seed has the largest matched F1 gain at the middle size. No compute intervention, asymptote or proof of a floor.|
|Do prompts or routing solve this? Limited pilot evidence.|pilot report excerpts, pilot table|raw reference vs baseline, matched nominal budget|Different cohorts. Higher budgets break the proposed recall ceiling.|
|Can results extend to a teacher or larger model?|Wave D and C2 inputs|require matched controls|Report new rows descriptively until reviewed.|

Data sources are data/wave*/metrics.json and the two pilot reports. Section 2 derives the diagnostic and cites the original decomposition. The written-check comparison is excluded because the cohorts and denominators differ. SURVEY.md and RESEARCH_PROGRAM.md motivate hypotheses only. Review each direction again when changing the frozen snapshot.
