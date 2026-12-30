> Historical record through E4. For the active ACL draft see [the current evidence and editorial review](REVIEW_ACL_2027.md) and [the research decision](../paper-brainstorm/p2/DECISION.md).

# Claim review before drafting

Primary outcome is pooled SolF1 at a separately fitted development threshold. Inspect unrounded results before comparing. PB denotes ProcessBench after excluding development problems.

|Question and finding|Evidence to inspect|Control|Limit or counterexample|
|---|---|---|---|
|RQ1. Is the absolute decision identified by the ranking term? A common shift preserves margins and best attainable SolF1.|theory.tex, constant-shift example|Fixed zero versus refitted cutoff|BCE breaks shift invariance. The result only applies to the pair term.|
|RQ2. Does pooling help beyond equal weighting? On full PB the default intervals favor L6 across all three models.|rq_effects, rq_components, data/rq/contrasts.csv|Matched Balanced, L3, original and added seeds|Math at the development cutoff is inconclusive. Larger scores on the composite can conceal lower Exact.|
|Does it generalize? At zero all three PRM800K means favor L3 over L6. All three transfer means do too.|rq_effects and components|Same logits and fixed zero, PB cutoff transferred to MR-GSM8K|The Math transfer interval includes zero. The protocol was exploratory. Zero is the classifier decision, not a generated verdict.|
|Can all-pairs ranking determine attainable utility? Two batches match loss and feasibility but have different oracle scores.|theory.tex and Appendix G|Singleton groups, permuted prefix assignments|Fixed-batch example. Fréchet–Hoeffding bounds are classical.|
|Does E3 confirm a gain? The primary interval includes both signs.|tables/external, data/e3/Qwen_contrasts.csv|Locked PB cutoff, three seeds, matched Balanced|Small clean cohort. Secondary pair task is synthetic.|
|Does the proxy add selection value? It matches always choosing L6 against Balanced on PB and loses on PRM800K.|rq_prediction and source_eta in data/rq/scores.csv|Dev SolF1, always L6|Paired signs share data. No independent model-selection guarantee.|
|Can pooled loss vanish when no cutoff works?|Equal-length counterexample in theory.tex|Repeat the calculation for balanced group means|Arbitrary scores with increasing lengths|
|Is the violation bound sharp?|Interval construction in theory.tex, bridge.csv|All errors individually feasible|Asymptotic statement from violations to oracle, not from train loss to deployment|
|Does the cutoff explain the L6 advantage?|Figure 4 and Table 2|Paired L3 oracle, both matched L4 weights|PRM800K lacks clear separation. E2 compares Balanced and L6 within a separate cohort|
|Does length amplify alarm differences?|Table 3, lengths.csv|Development medians frozen by class|No consistent amplification. Difficulty may confound comparisons|
|Do development targets transfer?|risk figure, risk and risk_other tables|Refit within each resampled development split|All L6 seeds miss the strict clean target on full PB. L3 leads on PRM800K Exact at the selected targets.|
|Does first-error crossing predict localization?|proxy table, development predictors only|Compare the same runs and two targets|The oracle ranking favors development SolF1. Shared data and related runs limit generalization.|
|Does better ordering suffice? L4 reduces T1 but increases T2 and T3.|losses, decomposition, run ledger|L1 at matched size and seed|Mean PB F1 falls on Qwen3.5. Seed 42 reverses F1. L4 changes the BCE coefficient too.|
|Which objective gives the highest replicated PB mean? L6.|losses, ledger, RAWP|L1, L3, L4 paired by seed|L2 and L5 have one seed. L6 beats L1 in F1 but sometimes loses Exact. Figure 4 adds paired inference conditional on the three trained seeds.|
|Does pooled AUROC select the same objective? Rankings reverse on PB and PRM800K.|losses and PRM ledger|L3 vs L6, same seeds|Mean only. No matched generative comparison.|
|Does the clean margin help? L6 improves F1 and lowers T3.|ledger|L5 at seed 42|Pair weights change. L5 still uses clean BCE.|
|Does L6 remove dispersion? Conditional reduction misses the program target.|losses, families and scaling|L1 vs L6|Conditional dispersion increases on both transfer models. Feasible populations change.|
|Is scaling sufficient? Residual dispersion remains.|scaling and ledger|fixed seed, same family|Training sizes count solutions. The plotted seed has the largest matched F1 gain at the middle size. No compute intervention, asymptote or proof of a floor.|
|Do prompts or routing solve this? Limited pilot evidence.|pilot report excerpts, pilot table|raw reference vs baseline, matched nominal budget|Different cohorts. Higher budgets break the proposed recall ceiling.|
|Can results extend to a teacher or larger model?|Wave D and C2 inputs|require matched controls|Full PB SolF1 falls in each matched distillation comparison. Batch size changes with scale. No universal floor follows.|

Original data sources include data/wave*/metrics.json and the two pilot reports. E2 uses data/rq and a separate training implementation in src/e2. Section 2 derives the diagnostic and cites the original decomposition. The written-check comparison is excluded because the cohorts and denominators differ. SURVEY.md and RESEARCH_PROGRAM.md motivate hypotheses only. Review each direction again when changing the frozen snapshot.

The follow-up table compares the bank and dual variants with original L6 on full PB at the same alarm targets. The bank uses detached histories. These are descriptive means over matched seeds. See data/risk/followup.csv and audit_wave_r.py.
