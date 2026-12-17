# Training a Step Classifier to Find the First Math Error

ACL review draft. In Overleaf set main.tex as the root. All generated inputs are tracked. The ACL files and four bibliography entries come from P1 commit 23be637. The paper derives the stopping rule and all metrics in Section 2. The original diagnostic is cited for attribution. No earlier paper is required to read or build this draft.

## Review path

1. Start with [the claim matrix](CLAIM_EVIDENCE_MATRIX.md). Read the abstract in opening.tex and the argument in main.tex.
2. Compare tables/losses.tex with tables/processbench_full.tex. Match seeds before comparing. Use tables/prm800k.tex to check the AUROC reversal. The smaller ProcessBench evaluation has its own ledger.
3. Inspect appendix.tex and tables/subsets.tex for the answer-correct slice, training defaults and negative pilots. A change in the feasible population can change conditional dispersion.
4. Check src/losses_6way.py for the actual pair weighting and src/metrics_p1.py for the threshold and interval definitions.

## Rebuild from the frozen results

Tested with Python 3.13 and Tectonic 0.17.0. Tectonic may download TeX packages on first use. Overleaf needs no Python.

~~~sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
make verify
make generate
make pdf
~~~

Verification checks the input manifest, metric identities, run means, central comparisons, citations and result macros. It rejects literal decimal results and compares every table and vector PDF with a fresh temporary build. It cannot judge the wording of a claim or detect every swap of two valid macros. Source defaults are separate from recorded run settings. The paper PDF may include build timestamps.

The original results_p2_scaleup/outputs archive supplies metrics.json. Only the training filename is retained in train_jsonl. The L4 pilots use the supplied decision reports. data/target.txt is a RESEARCH_PROGRAM.md excerpt. data/p1-table14.txt is an archived comparison excluded from the manuscript and generator. snapshot.sha256 covers the initial inputs and source code. Do not refresh it without reviewing changes.

Optional independent replay from the original archive, with no GPU required

~~~sh
python audit.py ../paper-brainstorm/results_p2_scaleup/outputs
~~~

This recomputes development cutoffs, point metrics, subsets and RAWP from the prediction files and checks dev/test problem separation within each evaluation. Bootstrap endpoints are read from the archive. The predictions, training corpora, exact launch overrides, checkpoints and GPU environment are outside this paper repository. This build reproduces the report from metrics. It does not establish bitwise training reproducibility.

## New waves

Place complete metrics.json files under data/waveD_*/ or data/waveC2_*/ using the existing datasets schema. Run make generate and make pdf. Each slot switches from pending to per-run results. Review comparisons before editing the narrative. New waves do not enter the initial means or frozen manifest automatically. To freeze a reviewed extension, append its input checksums to snapshot.sha256. Keep prediction files out of Git.

## Figure 1

data/example.json stores the two matched MATH traces from preds_processbench_full_test.jsonl in the named runs. We selected this pair to illustrate the change in interval overlap. Each point is a raw score minus the model-specific development cutoff. The ring marks the first strictly positive difference. The panels share the same vertical scale. Rebuild the optional PNG preview with pdftoppm -singlefile -scale-to 1500 -png figures/shared-cutoff.pdf figures/shared-cutoff. The separate pilot F1 values come from results_l4_pilots/pilot2a/runs/qwen35_4b_{within_margin,cross_margin}/pilot2a_metrics.json under datasets.processbench.sol_f1.

The worked examples paraphrase [ProcessBench math.json](https://huggingface.co/datasets/Qwen/ProcessBench/blob/3bdcd5371ed567559a78f559c01c13a6deee7604/math.json), records math-47 and math-977. The corrections are ours. data/trace-labels.json preserves the zero-based labels, normalized problem keys and SHA-256 of the newline-joined original steps. Both prediction files were matched by solution ID, problem key, label, step count and final-answer flag.
