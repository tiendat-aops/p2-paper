"""Optional replay against original prediction archive."""

import sys, json
from pathlib import Path
from src.metrics_p1 import (
    SolutionTrace,
    fit_sol_f1_threshold,
    evaluate_p1_decomposition,
    predict_first_error_step,
)

for path in sorted(Path("data").glob("wave*/metrics.json")):
    for ds, m in json.loads(path.read_text())["datasets"].items():

        def read(part):
            p = Path(sys.argv[1]) / path.parent.name / f"preds_{ds}_{part}.jsonl"
            rows = list(map(json.loads, p.read_text().splitlines()))
            return rows, [
                SolutionTrace(
                    **{
                        k: r[k]
                        for k in (
                            "solution_id",
                            "problem_id",
                            "step_scores",
                            "first_error_step",
                        )
                    }
                )
                for r in rows
            ]

        _, dev = read("dev")
        rows, test = read("test")
        assert not {t.problem_id for t in dev}.intersection(t.problem_id for t in test)
        t = fit_sol_f1_threshold(dev)
        for k, v in evaluate_p1_decomposition(test, t).to_dict().items():
            assert abs(v - m[k]) < 1e-7, (path, ds, k, v, m[k])
        for sub, vals in m.get("subset_breakdown", {}).items():
            out = evaluate_p1_decomposition(
                [x for x, r in zip(test, rows) if r["subset"] == sub], t
            ).to_dict()
            for k, v in vals.items():
                assert round(out[{"t1": "t1_misordering"}.get(k, k)], 2) == v
        raw = [
            x
            for x, r in zip(test, rows)
            if x.is_erroneous and r.get("final_answer_correct") is True
        ]
        assert len(raw) == m.get("rawp_n", 0)
        if raw:
            pred = [predict_first_error_step(x.step_scores, t) for x in raw]
            assert (
                round(
                    100
                    * sum(a == x.first_error_step for a, x in zip(pred, raw))
                    / len(raw),
                    2,
                )
                == m["rawp_exact_acc"]
            )
            assert (
                round(100 * sum(a > 0 for a in pred) / len(raw), 2)
                == m["rawp_any_error_detect"]
            )
    print(path.parent.name)
