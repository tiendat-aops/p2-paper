> Historical record through E4. For the active ACL draft see [the current evidence and editorial review](REVIEW_ACL_2027.md) and [the research decision](../paper-brainstorm/p2/DECISION.md).

# P2 experimental record · 24 December 2026

**RQ1.** Which training comparisons help a one-pass LLM verifier catch the first error while accepting clean solutions? The ranking term should penalize conflicts with the largest valid score. The violation proxy bounds attainable utility on fixed scores. Translation invariance leaves the zero decision undetermined.

**RQ2.** Do the learned scores help at the default boundary and with a cutoff fitted only on development data? Keep the original Qwen3.5-4B L6 minus Balanced comparison at the dev cutoff and the original three seeds separate. The five extra seeds, default decision, selection diagnostic and transfer are exploratory. No benchmark in this snapshot serves as blind confirmation.

## Evidence review

|Study|What it resolves|What remains|
|---|---|---|
|Pilot 1 and router replay|The tested reference prompt missed its pilot gate. The router alone did not justify expansion.|No conclusion about all contextual evidence or the full confirmation pipeline.|
|Waves A–C, 25 runs|BCE, within, pooled, cross-error and clean comparisons expose a conflict between step ranking and stopping. Within ranking reduces T1 but can raise T2 and T3.|The original relative reduction target of 30% on T2/Feas was missed. Scale and backbone comparisons also change update or batch counts.|
|D and C2, six runs|Written distillation lowers full PB SolF1 against matched plain L6. The 9B run does not establish a compute floor.|No causal computation intervention. Keep in appendix.|
|Wave R, 21 runs|Matching the BCE coefficient leaves a gap over within ranking. Hardest-negative and risk variants do not beat L6 in mean Exact at the tested targets.|Alarm choices were exploratory. The strict clean target does not transfer reliably.|
|E1|A high valid score can disappear under averaging. The bound concerns the best threshold. Frozen-logit gradients and length strata are diagnostic.|No causal demonstration of dilution during learning.|
|E2, 72 fresh training runs|Default gains on PB survive both controls. At zero the PRM800K comparison with L3 reverses. Test violations fall without a uniform utility gain.|No proof of improved mathematical understanding or a universally useful selector.|
|External transfer|PB cutoffs applied without target tuning to three full MR-GSM8K cohorts. The Qwen sign against Balanced changes between original and extra seeds.|No transfer win over L3 at zero. The Math interval includes zero.|

## Theory and closest alternatives

- [x] T1. Show dilution in an equal-length construction. Compare pooled pairs, per-group averages and smooth maxima. See theory.tex and data/focus/toy.csv.
- [x] T2. Prove the pair-to-cutoff inequality, including ties, empty prefixes and sharpness along a sequence with zero ordering failures. The softplus step can still be loose. The independent sweep checks 8,626 small configurations, the three example traces, 160 sharpness cases and 36 archived evaluations.
- [x] T3. Derive simultaneous bounds for a fixed scorer under independent class-conditional sampling. Keep them separate from bootstrap intervals with repeated problems.
- [ ] T4. Complete a priority check. Compare the exact proposition against ROC area versus maximal separation, bipartite ranking regret, top-ranked negatives, multiple-instance AUC, and interval coverage. Record each theorem, assumptions, implication for P2 and counterexample in the claim matrix. Start with [Zhu et al.](https://proceedings.mlr.press/v202/zhu23l.html). Avoid claiming novelty for smooth pooling or the concentration inequality.

## E1 · Existing predictions

Jetstream replay completed on 21 December. [Results and caveats](../paper-brainstorm/p2/analysis/e1/README.md). ProcessBench source labels serve as strata. PRM800K lacks detailed difficulty labels. The gradient comparison uses frozen scores.

- [x] Match identifiers, labels, lengths and seeds across Wave A and the two matched BCE controls from Wave R. Verify threshold, Exact, CleanAcc, SolF1 and BestG against metrics.json. Use full ProcessBench and held-out PRM800K separately.
- [x] Refit the development threshold on each of 2,000 paired problem draws. Report test SolF1, diagnostic oracle and paired differences. See Figure 4 and data/focus/contrasts.csv.
- [x] Compute both violation rates, the lower bound, oracle and decomposition on each seed. Report the PRM800K disagreement in Table 2.
- [x] Split positive lengths at the lower development median per class and dataset. Split before the first error, retain first-step errors separately. See Table 3 and data/focus/lengths.csv for subset counts.
- [x] Compare length bands within the same difficulty or source stratum. Use available subset labels, state when finer difficulty labels are unavailable and flag sparse cells. Report per-seed differences on the same solutions. Do not infer a length effect from marginal rates.
- [x] For a fixed common set of pairs, compute the largest valid step's share of the absolute within-group ranking gradient. For L6 normalize exponentials of valid scores divided by temperature. For the control normalize the sigmoid derivatives of the pair losses. Exclude BCE, evaluate both rules on the same frozen scores, and report shares by length with tied maxima identified. Record this as a gradient diagnostic on fixed scores.
- [x] For cutoff stability, use nested random subsets of 25%, 50% and 100% of development problems, shared across methods and seeds. Use 2,000 draws with RNG seed 20261219. Keep all solutions of each selected problem. Record and omit draws missing a class. Hold test fixed and report median and central 95% range of cutoffs and test SolF1 per seed. Treat this as sensitivity analysis.

## E2 · Matched objective comparison, complete

- [x] Three models × three losses × eight seeds, 24 complete checkpoints per model. Qwen3.5-4B and Math-7B used the RTX 5090. Gemma used Jetstream A100. N=2,000, two epochs, batches 8/8/4 for Qwen 4B/Gemma/Math. Original seeds 42, 1337, 2026. Added 17, 101, 314, 777, 2718 after viewing earlier results. Do not pool the Wave A and E2 runs.
- [x] Balanced averages pair losses inside each nonempty valid group before averaging groups. L6 smooths scores first. L3 weights by group size and falls back to full BCE for a batch without pairs. The primary aggregation control is Balanced. See src/e2/test_e2.py and the [hardware records](../paper-brainstorm/p2/rtx5090/README.md).
- [x] Recomputed strict zero and dev cutoff results for both benchmarks. Checked six predictions and metrics per E2 run against DONE. Compared metadata within backbone and IDs, labels and lengths across runs. Local inventory stores digests of configs, manifests and DONE. Large model weights remain remote.
- [x] Replayed default decisions for the 52 historical runs separately. Reported original, extra and all seed contrasts for E2. Paired 2,000 problem draws resample source development and target test separately. The default cutoff never changes. Intervals condition on the observed seeds, with no multiplicity correction.
- [x] Checked smaller development eta as a selector against higher development SolF1 and always L6. The test eta in Table 6 is a diagnostic only.

## Next steps in execution order

### P0 · Close the external evaluation and data audit

- [x] All eight seeds of all three objectives on Qwen 4B and Gemma scored 2,532 solutions in 2,303 normalized question groups. Match UUID, normalized question hash, label and step count to the source. The protocol removes 467 exact normalized matches from 2,999 records. See [external protocol](../paper-brainstorm/p2/external/README.md). Evaluate P2 SolF1. Do not report the benchmark's composite as our metric.
- [x] Math-7B resumed at checkpoint six after a segmentation fault. All 24 completed with the original settings. Verified checksums, IDs, labels, lengths, thresholds and replayed metrics before incorporating Math.
- [x] Repeated PB evaluation on the common 3,128 examples after excluding 14 solutions truncated by any tokenizer. All mean contrasts against both controls kept their signs at the original thresholds. See data/rq/sensitivity.csv.
- [ ] Audit semantic and template overlap in the transfer data. Check the priority of the theorem under T4 before any novelty claim.

### P1 · Discriminate recognition from score shifts, after freezing the test

- [ ] Build a fresh set of valid/invalid next-step pairs with identical problem and valid prefix, balanced edit directions, independent mathematical review and hidden labels. Include alternative valid derivations. Lock exclusions before scoring. Determine sample size by a paired precision calculation on separate pilot problems. Reuse final E2 heads, with no fine-tuning.
- [ ] On Qwen3.5-4B compare L6 and Balanced at matched seeds. Report the fraction of wrong steps scoring above their valid counterpart, giving half credit for ties. Secondary checks are joint correctness at zero, L3, and per-type errors. Bootstrap by original problem. An inconclusive difference does not support a recognition claim. A gain confined to the fitted rule supports only a decision-specific claim.
- [ ] For a specific dilution claim, predefine a paired intervention adding verified easy prefix steps while preserving the critical inference. Compare loss-by-intervention changes in false alarms and Exact with the same dev cutoff. Control position and token count where possible. If no such matched edit is possible, keep dilution as a counterexample only.

### P2 · Conditional training only

No additional scale, seed, distillation or L7 sweep is planned. If a claim against BCE on the extended cohort is essential, first audit whether the original L1 runs match E2. Only train missing matched L1 seeds. A separate generative experiment is necessary only for a claim about native text verdicts. An anchoring intervention needs a new protocol if the default deficit replicates on fresh problems. Do not tune it on the reported tests.

## E3 · Locked external evaluation

The [frozen protocol](../paper-brainstorm/p2/e3/PROTOCOL.md) uses the subset of Hard2Verify that fits both tokenizers after overlap screening. The sample is small. The separate inverse-checked arithmetic pairs remain a diagnostic. Independent human validation of varied continuations remains open. See the [execution record](../paper-brainstorm/p2/e3/README.md).

- [x] Before reading any new test outputs, select one labeled cohort with both classes. Document provenance, overlap with all prior splits, normalized duplicate checks, sample sizes by class and problem, exclusions and frozen IDs with hashes. Estimate precision on historical data. Do not call a reused test set independent.
- [x] Freeze the scorer, dev data, strict crossing convention and original plateau tie rule. One primary contrast is pooled test SolF1 of L6 minus the balanced control. Tune one cutoff per model on dev only. L3 is contextual. Record Exact, CleanAcc, oracle, violations and both costs as secondary diagnostics.
- [x] Resample problems on dev and test separately with replacement, retaining all their solutions. Share draws across methods and seeds. Refit dev on each draw, average differences across the three fixed seeds, then take percentile endpoints over 2,000 draws. Report individual seeds and any draws missing a class. Keep oracle results separate.
- [x] Freeze the report after this comparison. A strictly positive lower endpoint supports a gain on the chosen cohort. A strictly negative upper endpoint favors the control. Otherwise the incremental benefit remains unresolved. Report effect magnitude regardless of sign. No claim of equivalence based on a null result.

### Completed E3 and post hoc audit

All 18 evaluations passed integrity checks. No bootstrap draw dropped a class. The frozen primary comparison remains unresolved. See data/e3, [individual seeds and contrasts](../paper-brainstorm/results_p2_e3/) and the [audit](../paper-brainstorm/p2/analysis/POST_E3.md). The new pairing example and envelope were developed after seeing these results. Do not use Hard2Verify again as a fresh test.

Before new training, check identical prefixes at fixed batch positions and individually on a separate pilot. For a length hypothesis, compare the original pooling rule to log-mean-exp at identical temperature. For a pairing hypothesis, vary only diagonal versus off-diagonal mass among nonempty prefixes, preserving total prefix and clean weights. Choose one after review and define a fresh primary contrast. No new GPU queue is scheduled.

## Rebuild checks

Run from the manuscript directory. Use the pinned build requirements and NumPy for replay. All three transfer cohorts are complete. Regenerate into the research workspace and compare before replacing any snapshot. Keep the primary E3 contrast at the development cutoff. Report the default rule and L3 as secondary checks on the same test cases.

~~~sh
cd ../paper-brainstorm
uv run p2/analysis/rq_replay.py
uv run p2/analysis/rq_length.py
for f in scores contrasts historical inventory sensitivity; do cmp results_p2_e2/rq/$f.csv ../p2-cross-margin-paper/data/rq/$f.csv; done
cd ../p2-cross-margin-paper
uv run --with-requirements requirements.txt python generate.py
uv run --with-requirements requirements.txt make PYTHON=python pdf
~~~

E1 regeneration from the manuscript directory follows.

~~~sh
set -e
research=../paper-brainstorm/p2/analysis
for script in replay bridge lengths; do python3 "$research/$script.py"; done
for file in scores contrasts bridge toy lengths; do cmp "$research/$file.csv" "data/focus/$file.csv"; done
python3 generate.py
make PYTHON=python3
~~~

When adding a result, record the run IDs, split hashes, script version and date next to the corresponding item. Review the diff before updating the snapshot manifest. Keep the protocol in the working draft until the planned tests are completed or explicitly retired.

## After expert feedback · 24 December 2026

- [x] Compute the marginal envelope, observed pairing gap and cutoff loss for each of the 72 checkpoints on the existing tests and 18 on Hard2Verify. See tables/attribution.tex and figures/pairing-supplement.pdf. The accounting is descriptive.
- [x] Reconstruct prefix token IDs and batch widths, and estimate uncertainty for clean acceptance with the original paired dev/test draws. See the [feedback audit](../paper-brainstorm/p2/analysis/EXPERT_REVIEW.md).
- [ ] First replay the four sign changes under controlled padding, batch order and precision on a separate diagnostic copy. Preserve the locked predictions.
- [ ] Prioritize testing an anchor on group extrema if a fresh cohort is feasible. Freeze L6 ranking, seeds, data, temperature and diagonal mass. Match initial anchor gradient scale on a training-only pilot and compare against BCE. Freeze a single primary contrast at zero. A gain confined to the oracle does not support an anchoring mechanism. No new training has started.
- [ ] Use a separate pilot for natural continuation triples and paired precision planning. Avoid setting a universal clean count. Defer pooling and diagonal interventions to avoid changing several mechanisms at once.

## Revision after the second review · original proposal before E4

This supersedes the four-cell interpretation in the V2 discussion brief and the earlier proposal to replace BCE in a frozen L6 loss. The original E2 and E3 comparisons stay locked. No new model results are available.

**Question.** Does ranking help a one-pass verifier once training already penalizes false stops and missed errors at zero?

Use margin one for pairs, half for each anchor and the existing smooth maximum temperature 0.15. Use fixed numbers of flawed and clean traces per training batch, both positive. A batch containing only empty flawed prefixes still has clean negatives. Keep the data stream, sampled IDs, number of steps, initialization, schedule and evaluation identical across arms. Pilot the sampling plan on training data and log reuse by class. A different sampler requires rerunning historical comparators for a matched claim.

Let $R_V,R_U,R_C$ be the three summands of $R_0$, already divided by $n,n,k$. Write $\rho$ for the fraction of nonempty flawed prefixes. With $s$ denoting softplus, define

$$
P_m = \frac{1}{2n^2}\sum_{i,j:\,U_j\ \mathrm{nonempty}}s(1+\tilde U_j-V_i)
      +\frac{1}{2nk}\sum_{i,l}s(1+\tilde C_l-V_i).
$$

Use $S_m=((1+\rho)R_V+R_U+R_C)/2$ as the separable comparison. This is the sum of the two half-margin penalties for each pair with exactly the same pair weights. In particular $P_m\le S_m$. The original proposal matches the negative group mix but weights total positive and negative occurrences equally. The anchor instead has negative mass $1+\rho$ per unit positive mass. An extra pair term changes gradient allocation even after margin matching.

|Status|Objective|Question|
|---|---|---|
|Primary control|$R_0$|How well does the anchor work alone?|
|Primary intervention|$R_0+\lambda P_m$|Does adding pair comparisons help?|
|Mechanism control|$R_0+\lambda S_m$|Does the pair term outperform the same extra occurrences without coupling?|
|Context only|Historical L1 and L6|How do the previous objectives compare under compatible evaluation?|

The mechanism control uses the same $\lambda$ as the intervention. It matches incidence, not gradient norms. No claim about cross-problem pairs alone follows because $P_m$ includes diagonal pairs.

1. **Instrumentation.** Log step counts, empty prefixes, pair counts, head bias, per-batch BCE residual, the full training-split residual at frozen checkpoints, and separate sums of sigmoid scores for valid steps and errors. Record gradient norms and cosine similarities by loss on LoRA and head separately, before clipping and weight decay. Check no-pair batches and verify gradients of nonmaximal logits. For an optional offset-only diagnostic, fit a single intercept on training scores and evaluate both rules unchanged on fresh data.
2. **Pilot and freeze.** Use training-only batches for loss scaling. Select one common positive coefficient with a documented rule before outcome inspection. One option is the median ratio of anchor to pair gradient norms on the trainable backbone after warmup. Verify nonzero denominators. Freeze model, seeds, data hashes, budget, primary contrast, estimator, interval procedure, target precision, exclusion rules and stopping rule before fresh evaluation. No pilot choice may use PB, MR, PRM800K or Hard2Verify test outcomes.
3. **Precision.** Estimate paired discordance separately for Exact and CleanAcc on a pilot disjoint from confirmation. Estimate cluster size, class overlap by problem, cross-seed correlation and paired rate covariance. Simulate the full paired problem bootstrap at candidate cohort sizes. Use common resampled problem IDs across seeds and arms. Refit the cutoff within each independent dev draw for the secondary comparison. At equal rates with independent strata, zero effect and discordance 0.12 to 0.15, 250 problems per class give an approximate 95% half-width of 3.04 to 3.39 points. The nominal 1.75-point target would take about 753 to 941 per class under those assumptions. These are planning scenarios. Do not use them as unconditional minima.
4. **Decision.** Report paired intervention minus control in SolF1 points at zero, plus Exact and CleanAcc. Report the PB-style dev cutoff, oracle, and placement loss separately. Freeze the practical margin before testing. Equivalence requires its own prespecified test and adequate precision. A null result alone cannot establish redundancy. Scope remains diagnostic unless independent deployed gains support a method claim. Keep local step recognition separate.

The [V2 audit](../paper-brainstorm/p2/analysis/EXPERT_REVIEW_V2.md) records the derivations, empirical diagnostics and limits. The fresh dataset, coefficient, precision target and training budget remain open.


## E4 exploratory launch · 24 December 2026

Both train-only pilots passed. The [frozen E4 record](../paper-brainstorm/p2/e4/frozen.json) and [run notes](../paper-brainstorm/p2/e4/README.md) supersede the open choices for this exploratory cohort. Both queues started at 13:29 UTC. The same coefficient is used on both backbones. We fit it using the median of 24 LoRA gradient norm ratios after four warmup batches per model. Each arm starts from the original model. Stratification uses all training examples once per epoch, with ten solutions per batch and 400 updates over two epochs. The exploratory endpoint is full ProcessBench SolF1 at zero, B minus A by backbone, with B minus C as the mechanism comparison. Existing PRM800K and MR-GSM8K evaluations provide secondary evidence. Confirmation still requires fresh problems and a separate protocol. Keep E4 outcomes separate from E3.

### Round 3 interpretation note, after launch

No changes to the E4 arms, data, schedule, coefficient or primary endpoint. The added split term in C raises the relative coefficient of the error penalty by a batch-dependent amount. B minus C therefore cannot identify a pure interaction effect. For each backbone and dataset, additionally inspect C minus A, both component rates at zero and the development cutoff, oracle SolF1 and loss to cutoff placement. These are exploratory diagnostics. Keep diagonal variants out of this queue. The [round 3 audit](../paper-brainstorm/p2/analysis/EXPERT_REVIEW_V3.md) documents the calculations before any completed treatment comparison.

## E4 completed · 25 December 2026

All 18 runs completed. Keep all seeds in the primary estimate. Table E4 reports full ProcessBench, with B minus A at zero as the primary comparison by backbone. The original problem bootstrap conditions on the trained seeds. The [post hoc audit](../paper-brainstorm/p2/analysis/EXPERT_REVIEW_V4.md) checks sensitivity to each seed, pre-clip gradient norms, prefix ordering and precision assumptions. The primary estimate on Gemma changes sign when one seed is omitted. E4 has no matched BCE arm.

To reproduce, run `uv run p2/e4/audit_v4.py` from the research workspace. Compare runs.csv and sensitivity.csv in results_p2_e4/audit_v4 with data/e4 in this repository, and compare frozen.json with p2/e4/frozen.json. Generate all tables, then run the consistency checks and build the PDF. Keep post hoc shifts out of the primary table.

## E5 · Locked before training on 25 December 2026

The [protocol](../paper-brainstorm/p2/e5/PROTOCOL.md) specifies an internal confirmation on 974 original PRM800K trajectories across 728 held-out problems from the phase-two training source. There are 495 clean and 479 flawed solutions, including 246 questions represented in both classes. The screen checks previously used prompts, templates and similar text. Paraphrases and pretraining overlap remain possible. This cohort cannot establish out-of-domain generalization.

Each of two backbones uses ten new seed blocks with step BCE, anchor A and anchor plus ranking B. The primary paired contrast is A minus BCE at zero. Superiority requires positive lower endpoints on both backbones. Conditional on that gate, the upper endpoints for B minus A must both fall below two points for a noninferiority claim. The joint decision uses paired resampling of seeds and test problems with a sensitivity guard for seed variation. Precision may be inadequate for the second question. Development cutoffs and oracle scores remain secondary.

The [run record](../paper-brainstorm/p2/e5/README.md) links to input counts, the sealed analysis and the precision assumptions. All 60 runs passed integrity checks. The [locked analysis results](../paper-brainstorm/p2/e5/RESULTS.md) do not establish superiority of A over BCE at zero. The second gate remained closed. Report B minus A descriptively only.
