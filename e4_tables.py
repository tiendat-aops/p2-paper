"""Render exploratory E4 from the replay snapshot, retaining all paired seeds."""
import csv
import json
from pathlib import Path
from statistics import mean


def render():
    src = Path("data/e4")
    spec = json.loads((src / "frozen.json").read_text())
    seeds = spec["seeds"]
    ds = "processbench_full"

    def rows(name):
        with (src / f"{name}.csv").open() as f:
            return [r for r in csv.DictReader(f) if r["ds"] == ds]

    scores = {(r["model"], r["arm"], int(r["seed"])): r for r in rows("runs")}
    comparison = {(r["model"], r["contrast"]): r for r in rows("sensitivity") if r["rule"] == "zero"}
    assert len(scores) == 18 and len(comparison) == 6
    out = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
           r"Model & Arm & Exact & Clean & $H(0)$ & $H(t_d)$ & $H^*$ & \multicolumn{3}{c}{$\Delta H(0)$ vs.\ A by seed} \\",
           " & & & & & & & " + " & ".join(map(str, seeds)) + r" \\", r"\midrule"]
    for family, label in [("qwen", "Qwen3.5-4B"), ("gemma", "Gemma 3 4B")]:
        if family == "gemma":
            out.append(r"\midrule")
        for arm in "ABC":
            cases = [scores[family, arm, s] for s in seeds]
            row = [label if arm == "A" else "", arm]
            for key in ("exact0", "clean0", "H0", "Hdev", "oracle"):
                row.append(f"{mean(float(r[key]) for r in cases):.2f}")
            if arm == "A":
                row += ["---"] * len(seeds)
            else:
                effect = comparison[family, arm+"A"]
                for s, r in zip(seeds, cases):
                    delta = float(r["H0"]) - float(scores[family, "A", s]["H0"])
                    assert abs(delta - float(effect[f"s{s}"])) < 1e-8
                    row.append(f"${delta:+.2f}$")
            out.append(" & ".join(row) + r" \\")
    out.extend([r"\bottomrule", r"\end{tabular}"])
    Path("tables/e4.tex").write_text("\n".join(out) + "\n")
    notes = []
    for family, label in [("qwen", "Qwen"), ("gemma", "Gemma")]:
        r = comparison[family, "BA"]
        lo, hi, d = [float(r[k]) for k in ("conditional_lo", "conditional_hi", "delta")]
        assert lo < d < hi
        notes.append(f"{label} ${d:+.2f}$ [${lo:+.2f}$, ${hi:+.2f}$]")
    Path("tables/e4-note.tex").write_text(" and ".join(notes) + "%\n")
    Path("tables/e4-weight.tex").write_text(f"{spec['lambda']:.6f}%\n")
