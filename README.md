# P2 · ACL 2027 review draft

Start with [the manuscript](main.pdf), [the editorial and evidence record](REVIEW_ACL_2027.md) and [the research decision](../paper-brainstorm/p2/DECISION.md). The current draft studies how pooling valid steps affects the location of false alarms. The earlier material below documents exploratory work through E4.

The root file is main.tex. All active numerical inputs and figures live in the v13 subdirectories of data, tables and figures. Use Python 3.13, the pinned requirements, Arial, Tectonic and Poppler. The standalone archive needs only a LaTeX distribution with BibTeX.

~~~sh
uv run --offline --with-requirements requirements.txt python paper_v13.py
uv run --offline --with-requirements requirements.txt make acl PYTHON=python
~~~

The first command regenerates current artifacts. The second checks all snapshots and builds an anonymous, independently compiled archive under the neighboring research workspace's output/pdf folder. The comparison includes rendered pages and extracted text. For source reconciliation, import_v13.py reads the research archive. Keep the hash manifest fixed when checking evidence. Expensive prediction and resampling belong on the servers. See [analysis reproduction](../paper-brainstorm/p2/analysis/multiplicity/REPRODUCE.md).

## Historical notes through E4

# Training a Step Classifier to Find the First Math Error

ACL review draft. In Overleaf set main.tex as the root. Generated inputs are included in the local working tree. The ACL files and four bibliography entries come from P1 commit 23be637. The paper derives the stopping rule and all metrics in Section 2. The original diagnostic is cited for attribution. No earlier paper is required to read or build this draft.

## Current direction

Read [the experimental record](EXPERIMENTS.md) before scheduling new runs. Section 4 defines both decision rules. The matched results and per-rule breakdown are in Tables 3 and 7. See data/rq for the fixed E2 snapshot, src/e2 for its training code and data/e3 for the completed external study and its frozen protocol. The new theory is in theory.tex, paired results in results.tex and secondary analyses in support.tex. The frozen replay inputs live in data/focus. The raw archive and replay code live in the adjacent research workspace. Use the rebuild commands in the experimental record to compare them.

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

Wave D and C2 are frozen separately from the original means. The extension table reads scores from metrics.json and weights from data/wave_de_launch.txt extracted from logs/wave_de.log.

## Main figures

Figure 1 uses the synthetic three-solution batch. Figure 2 reads data/focus/toy.csv. Figure 3 combines the finite construction with per-seed scores from data/focus/bridge.csv. Figure 4 uses data/focus/contrasts.csv. Regenerate all vector figures with generate.py.

## Appendix example

data/example.json stores the two matched MATH traces from preds_processbench_full_test.jsonl in the named runs. We selected this pair to illustrate the change in interval overlap. Each point is a raw score minus the model-specific development cutoff. The ring marks the first strictly positive difference. The panels share the same vertical scale. Rebuild the optional PNG preview with pdftoppm -singlefile -scale-to 1500 -png figures/shared-cutoff.pdf figures/shared-cutoff. The separate pilot F1 values come from results_l4_pilots/pilot2a/runs/qwen35_4b_{within_margin,cross_margin}/pilot2a_metrics.json under datasets.processbench.sol_f1.

The worked examples paraphrase [ProcessBench math.json](https://huggingface.co/datasets/Qwen/ProcessBench/blob/3bdcd5371ed567559a78f559c01c13a6deee7604/math.json), records math-47 and math-977. The corrections are ours. data/trace-labels.json preserves the zero-based labels, normalized problem keys and SHA-256 of the newline-joined original steps. Both prediction files were matched by solution ID, problem key, label, step count and final-answer flag.

## Exploratory alarm targets

The main SolF1 analysis remains separate. Figure risk and tables risk, proxy and risk_other use the original 31 runs. For the risk correlations all proxy predictors come from development solutions. The E2 component table reports test violations separately from development selection. The oracle is a test-label diagnostic. The target choices followed inspection of the original results. The population bound does not certify the empirical cutoff.

For an optional replay with the archive, install NumPy 2.2.6 in the Python 3.13 environment and run

~~~sh
python audit_risk.py ../paper-brainstorm/results_p2_scaleup/outputs
~~~

The replay checks the development statistics, paired bootstrap and entire risk grid against data/risk. It isolates the runs listed in data and ignores later training jobs. The report build itself needs no raw predictions or NumPy.

## Follow-up training

The follow-up adds 21 runs to the initial 31. The proxy correlations retain their original cohort. The loss implementation is in src/risk/objectives.py. To verify the follow-up table from the archived predictions, run

~~~sh
python audit_wave_r.py ../paper-brainstorm/results_p2_scaleup/risk_v1
~~~
