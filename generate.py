"""Build all paper artifacts from the checked-in snapshot."""

import json, re
from pathlib import Path
from statistics import mean
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor

PB, PR = "processbench_full", "prm800k"
F, E, C, I, D, R, T, A, H, K = keys = (
    "sol_f1 exact_err_acc clean_acc t1_misordering t2_dispersion t2_over_feas t3_total step_auroc t3_clean_tradeoff t3_calibration_shift".split()
)
models = {
    "Qwen/Qwen3.5-4B": "Q",
    "Qwen/Qwen2.5-Math-7B-Instruct": "M",
    "google/gemma-3-4b-it": "G",
}
runs, future = {}, {"D": [], "C2": []}
for path in sorted(Path("data").glob("wave*/metrics.json")):
    x = json.loads(path.read_text())
    wave = path.parent.name.split("_")[0][4:]
    if wave in future:
        future[wave].append((path.parent.name, x))
        continue
    for ds, m in x["datasets"].items():
        f = m["feas"]
        for a, b in [
            (m[I] + f, 100),
            (m[D] + m["best_g"], f),
            (m[E] + m[T], m["best_g"]),
            (m[T], m[H] + m[K]),
            (m[R] * f, 100 * m[D]),
            (m[F] * (m[E] + m[C]), 2 * m[E] * m[C]),
        ]:
            assert abs(a - b) < 1e-7, (path, ds, a, b)
        for k in keys:
            lo, hi = m["ci95"][k]
            assert lo <= hi
    key = (models[x["model"]], x["train_size"], int(x["loss_type"][1]), x["seed"])
    assert key not in runs
    runs[key] = x
assert len(runs) == 25
seeds = [42, 1337, 2026]
losses = range(1, 7)
sizes = [500, 2000, 8000]


def group(l):
    return seeds if l in (1, 3, 4, 6) else [42]


def run(l, s=42, n=2000, b="Q", ds=PB):
    return runs[b, n, l, s]["datasets"][ds]


def avg(l, k=F, ds=PB):
    return mean(run(l, s, ds=ds)[k] for s in group(l))


def fmt(v):
    return f"{v:.1f}" if isinstance(v, float) else str(v)


def write(name, body):
    Path("tables", name + ".tex").write_text(body + "\n")


def table(name, head, rows):
    def line(row):
        assert len(row) == len(head)
        return " & ".join(map(fmt, row)) + r" \\"

    write(
        name,
        "\n".join(
            [
                r"\begin{tabular}{@{}l" + "r" * (len(head) - 1) + r"@{}}\toprule",
                line(head),
                r"\midrule",
                *map(line, rows),
                r"\bottomrule\end{tabular}",
            ]
        ),
    )


table(
    "losses",
    "Loss Seeds F1 Exact Clean T1 T2 R T3 AUC PR-F1 PR-AUC".split(),
    [
        [
            f"L{l}",
            len(group(l)),
            *[avg(l, k) for k in keys[:8]],
            avg(l, F, PR),
            avg(l, A, PR),
        ]
        for l in losses
    ],
)
order = sorted(runs, key=lambda t: ("QMG".index(t[0]), t[1], t[2], t[3]))


def label(t):
    b, n, l, s = t
    return f"{b}/{n}/L{l}/{s}"


def interval(m, k):
    return "[%.1f, %.1f]" % tuple(m["ci95"][k])


for ds in [PB, PR, "processbench"]:
    rows = []
    for t in order:
        m = runs[t]["datasets"][ds]
        rows.append(
            [
                label(t),
                m[F],
                interval(m, F),
                m[E],
                m[C],
                m[I],
                m[D],
                m[R],
                interval(m, R),
                m[T],
                m[H],
                m[K],
                m[A],
            ]
        )
    table(ds, "Run F1 CI Exact Clean T1 T2 R CI T3 TO Cal AUC".split(), rows)
subs = ["gsm8k", "math", "olympiadbench", "omnimath"]
rows = []
for t in order:
    m = runs[t]["datasets"][PB]
    assert m["rawp_n"] == run(1)["rawp_n"]
    rows.append(
        [
            label(t),
            *[
                " / ".join(fmt(m["subset_breakdown"][sub][k]) for k in (F, E, C))
                for sub in subs
            ],
            m["rawp_exact_acc"],
            m["rawp_any_error_detect"],
        ]
    )
table("subsets", "Run GSM8K MATH OlympiadBench Omni-MATH Exact Any".split(), rows)


def pilot(pattern):
    return [
        [c.strip() for c in line.split("|")[1:-1]]
        for line in next(Path("data").glob(pattern)).read_text().splitlines()
        if line.startswith("| ")
    ]


p = pilot("PILOT1*")[2:7]
r = [row for row in pilot("PILOT2*") if row[0] == "25%"]


def val(cell):
    return float(re.search(r"\d+\.\d+", cell)[0])


table(
    "pilot",
    ["Condition", "F1", "R", "FPR"],
    [
        [name, *[val(row[i]) for i in (1, 6, 8)]]
        for name, row in zip(
            ["Written", "Raw reference", "Blind", "Unmasked", "Invariant"], p
        )
    ],
)
table(
    "router",
    ["Gate", "Calls", "Tokens", "Recall", "F1"],
    [
        [row[1].replace(" router", ""), *[val(row[i]) for i in (2, 3, 4, 7)]]
        for row in r
    ],
)
for wave, entries in future.items():
    if not entries:
        write(
            wave,
            r"\pending{"
            + {"D": "Written log-odds distillation", "C2": "Qwen3.5-9B"}[wave]
            + r" (Wave "
            + wave
            + ").}",
        )
    else:
        lines = []
        for name, x in entries:
            assert re.fullmatch(r"[\w.-]+", name)
            lines.append(r"\par\noindent\textnormal{" + name.replace("_", r"\_\allowbreak{}") + r"}\par")
            for ds, m in x["datasets"].items():
                assert re.fullmatch(r"[\w.-]+", ds)
                lines.append(
                    r"\textnormal{"
                    + ds.replace("_", r"\_\allowbreak{}")
                    + r"} F1 "
                    + fmt(m[F])
                    + ", Exact "
                    + fmt(m[E])
                    + ", R "
                    + fmt(m[R])
                    + r".\par"
                )
        write(wave, "\n".join(lines))
nums = {}
for l, w in zip(losses, "One Two Three Four Five Six".split()):
    for k, nm in zip(keys, "F Ex Cl I D R T A H K".split()):
        nums[w + nm] = avg(l, k)
    nums[w + "Pr"] = avg(l, F, PR)
    nums[w + "Rpr"] = avg(l, R, PR)
    nums[w + "AucPr"] = avg(l, A, PR)
    nums[w + "Seed"] = run(l)[F]
    nums[w + "End"] = run(l, n=8000)[F] if l in (1, 6) else avg(l)
    nums[w + "Gap"] = avg(6) - avg(l)
for s, w in zip(seeds, ["First", "Second", "Third"]):
    nums[w] = run(6, s)[F]
for b, w in zip("QMG", ["Base", "Math", "Gem"]):
    for l, a in zip([1, 4, 6], ["Bce", "Within", "Cross"]):
        nums[w + a] = run(l, b=b)[F]
        nums[w + a + "R"] = run(l, b=b)[R]
nums.update(
    Reduction=100 * (1 - avg(6, R) / avg(1, R)),
    Small=run(1, n=500)[F],
    EndQ=run(6, n=8000)[R],
    EndM=run(6, n=8000, b="M")[R],
    MidQ=run(6)[R],
    FiveTseed=run(5)[T],
    SixTseed=run(6)[T],
    Raw=run(1)["rawp_n"],
    Low=min(val(x[6]) for x in p),
    High=max(val(x[6]) for x in p),
    Bare=val(p[0][8]),
    Ref=val(p[1][8]),
    Gate=val(r[0][4]),
    Meta=val(r[1][4]),
    Count=len(runs),
    Wrong=run(1)["n_err"],
    Clean=run(1)["n_clean"],
    Full=run(1)["n_err"] + run(1)["n_clean"],
    Prm=sum(run(1, ds=PR)[k] for k in ["n_err", "n_clean"]),
)
for k, nm in [("lr", "Rate"), ("epochs", "Epochs")]:
    (nums[nm],) = {str(x[k]) for x in runs.values()}
for n, nm in zip(sorted({t[1] for t in runs}), ["SmallN", "MidN", "BigN"]):
    nums[nm] = n
(nums["Batch"],) = {x["batch_solutions"] for t, x in runs.items() if t[0] != "M"}
(nums["MathBatch"],) = {x["batch_solutions"] for t, x in runs.items() if t[0] == "M"}
nums["Seed"], nums["Other"], nums["Last"] = seeds
train = Path("src/train_p2_scaleup.py").read_text()
loss = Path("src/losses_6way.py").read_text()
for name, opt in [
    ("Rank", "lora_r"),
    ("Length", "max_length"),
    ("Margin", "margin"),
    ("Draws", "n_boot"),
]:
    nums[name] = re.search("--" + opt + r'".*?default=([\d.]+)', train)[1]
nums["Tau"] = re.search(r"tau_smoothmax: float = ([\d.]+)", loss)[1]
nums["Lambda"], nums["WithinWeight"] = sorted(
    set(re.findall(r"([\d.]+) \* base_bce", loss))
)
nums["Cap"] = re.search(r"pw_val = min\((\d+)", loss)[1]
nums["Target"] = re.search(r"ge (\d+)", Path("data/target.txt").read_text())[1]
nums["Budget"] = r[0][0].strip("%")
nums["RawOne"], nums["RawSix"], nums["AnySix"] = [
    run(l)[k]
    for l, k in [
        (1, "rawp_exact_acc"),
        (6, "rawp_exact_acc"),
        (6, "rawp_any_error_detect"),
    ]
]
write(
    "values",
    "\n".join(
        r"\newcommand{\res" + k + "}{" + fmt(v) + "}" for k, v in sorted(nums.items())
    ),
)

# Fixed coordinates in PDF points. Marker shapes and direct labels survive grayscale.
blue, red, gold, ink = "#176083", "#B44031", "#E6AC47", "#182F42"


def chart(name, w, h):
    return Canvas("figures/" + name + ".pdf", pagesize=(w, h), invariant=1)


def txt(x, y, v, color=ink, align="left", size=10):
    c.setFillColor(HexColor(color))
    c.setFont("Helvetica-Bold" if size > 10 else "Helvetica", size)
    {"left": c.drawString, "right": c.drawRightString, "mid": c.drawCentredString}[
        align
    ](x, y, fmt(v))


def box(x, y, w, h, col):
    c.setFillColor(HexColor(col))
    c.rect(x, y, w, h, fill=1, stroke=0)


c = chart("decomposition", 300, 162)
for j, (k, col) in enumerate(
    zip(("T1  ordering", "T2  dispersion", "T3  cutoff"), (blue, red, gold))
):
    box(6 + j * 102, 148, 8, 8, col)
    txt(18 + j * 102, 148, k)
for l in losses:
    y = 142 - l * 20
    txt(5, y + 3, "L" + str(l))
    x = 26
    for k, col in zip((I, D, T), (blue, red, gold)):
        w = avg(l, k) * 4.4
        box(x, y, w, 14, col)
        if w > 22:
            txt(
                x + w / 2, y + 3, avg(l, k), "#FFFFFF" if col != gold else ink, "mid", 9
            )
        x += w
    txt(x + 4, y + 3, 100 - avg(l, E))
txt(26, 4, "Missed first errors (% of erroneous solutions)")
c.save()
for name in ["scaling", "families"]:
    scale = name == "scaling"
    c = chart(name, 320, 186)
    series = [1, 6] if scale else [1, 4, 6]
    for j, l in enumerate(series):
        col = {1: blue, 4: red, 6: "#007660"}[l]
        box(47 + 93 * j, 171, 12, 4, col)
        txt(63 + 93 * j, 169, {1: "L1 BCE", 4: "L4 within", 6: "L6 cross"}[l])
    for i, k in enumerate([F, R]):
        x = 24 + i * 161
        txt(x, 148, ["SolF1", "T2/Feas (%)"][i], size=11)
        low = [55, 25][i] if scale else [45, 25][i]

        def height(v):
            return 23 + (v - low) * (6 if scale else 4.8)

        for v in range(low, low + (16 if scale else 21), 5):
            y = height(v)
            txt(x - 4, y - 3, v, ink, "right", 9)
            box(x, y, 128, 0.5, "#BACAD0")
        for j, l in enumerate(series):
            col = {1: blue, 4: red, 6: "#007660"}[l]
            prev = None
            for h, a in enumerate(sizes if scale else "QMG"):
                xx = x + 18 + 46 * h
                if j == 0:
                    txt(xx, 7, str(a), ink, "mid", 9)
                yy = height((run(l, n=a) if scale else run(l, b=a))[k])
                if scale:
                    c.setStrokeColor(HexColor(col))
                    c.setLineWidth(1.6)
                    if prev:
                        c.setDash([4, 2] if j == 0 else [])
                        c.line(*prev, xx, yy)
                    prev = xx, yy
                    box(xx - 3, yy - 3, 6, 6, col)
                else:
                    box(xx - 13 + 10 * j, yy - 3, 7, 7, col)
    c.save()

# Selected traces. Subtract each run's dev cutoff to align the decision boundary.
pair = json.loads(Path("data/example.json").read_text())
assert [r["solution_id"] for r in pair["4"]["examples"]] == [
    r["solution_id"] for r in pair["6"]["examples"]
]
c = chart("shared-cutoff", 530, 234)
muted, light = "#52647A", "#B6C1CB"
rust, pine = "#B5421B", "#006F6B"


def stroke(x, y, end_x, end_y, color, width=1, dash=()):
    c.setStrokeColor(HexColor(color))
    c.setLineWidth(width)
    c.setDash(list(dash))
    c.line(x, y, end_x, end_y)


def point(x, y, radius, color):
    c.setFillColor(HexColor(color))
    c.circle(x, y, radius, fill=1, stroke=0)


def stop_marker(x, y, color):
    point(x, y, 6.4, "#FFFFFF")
    point(x, y, 5.6, color)
    point(x, y, 2.2, "#FFFFFF")


labels = json.loads(Path("data/trace-labels.json").read_text())
assert [x["id"] for x in labels] == ["math-47", "math-977"]
assert labels[1]["final_answer_correct"]


def formula(x, y, expression, color=ink):
    # A vertical bar switches between regular and subscript text.
    for i, token in enumerate(expression.split("|")):
        sub = i % 2
        font, size = "Times-Roman", 8 if sub else 12
        c.setFont(font, size)
        c.setFillColor(HexColor(color))
        c.drawString(x, y - 3 * sub, token)
        x += c.stringWidth(token, font, size)


txt(3, 221, "Where does the verifier stop?", ink, size=14)
box(270, 220, 10, 10, "#FDE8B3")
txt(285, 221, "First error")
stroke(360, 225, 378, 225, muted, 1.1, (3, 2))
txt(384, 221, "Dev cutoff")
stop_marker(461, 225, ink)
txt(472, 221, "First alarm")
stroke(2, 211, 527, 211, ink, 0.9)
stroke(2, 97, 527, 97, "#C8D0DA", 0.65)
txt(4, 195, "Worked examples", muted, size=11.5)
for j, (topic, given, wrong, fix) in enumerate([
    ("Logarithms", "Let y = log|10| x.  Then log|x| (1/100) = −2/y.",
     "2y − log|x| (1/100) = 2y + 2y", "2y + 2/y"),
    ("Ellipse", "Center (−1, 0), semiaxes 7 and 5.",
     "Foci at (−1, 0) and (6, 0)", "Foci at (−1 ± 2√6, 0)"),
]):
    y = 174 - j * 94
    txt(4, y, "AB"[j] + "    " + topic, ink, size=12)
    txt(234, y, labels[j]["id"].upper(), muted, "right", 9)
    formula(4, y-18, given)
    box(3, y-42, 232, 18, "#FDE8B3")
    txt(8, y-36, "Step 2", ink, size=10)
    formula(55, y-36, wrong)
    txt(8, y-56, "Fix", pine, size=10)
    formula(55, y-56, fix, pine)
    txt(4, y-72, ["The reciprocal disappears.", "The distance sum is correct (2 × 7 = 14)."][j], muted)
for l, left, heading in [(4, 271, "L4   Within solution"), (6, 414, "L6   Across solutions")]:
    rows = pair[str(l)]["examples"]
    threshold = run(l)["threshold"]
    txt(left + 48, 195, heading, ink, "mid", 11.5)
    for j, row in enumerate(rows):
        scores = [v - threshold for v in row["step_scores"]]
        gold_step = row["first_error_step"]
        alarm = next(k for k, v in enumerate(scores, 1) if v > 0)
        assert gold_step == 2 and len(scores) == 4
        assert alarm == ({4: [4, 1], 6: [2, 2]}[l][j])
        assert -8 < min(scores) and max(scores) < 12
        color = pine if alarm == gold_step else rust
        outcome = "Correct" if alarm == gold_step else "Early" if alarm < gold_step else "Late"
        base = 135 - 94 * j
        xs = [left + k * 32 for k in range(4)]
        ys = [base + v * 2.55 for v in scores]
        assert row["solution_id"].endswith(labels[j]["id"])
        assert gold_step == labels[j]["label"] + 1
        txt(left + 48, base + 38, f"{outcome} at step {alarm}", color, "mid", 11)
        box(xs[gold_step-1] - 10, base-31, 20, 63, "#FDE8B3")
        stroke(left-11, base, left+107, base, muted, 1, (3, 2))
        for k in range(1, len(xs)):
            active = k < alarm
            stroke(xs[k-1], ys[k-1], xs[k], ys[k], color if active else light,
                   2.1 if active else 1.2)
        for k, (x, y) in enumerate(zip(xs, ys), 1):
            if k == alarm:
                stop_marker(x, y, color)
            else:
                point(x, y, 2.7 if k < alarm else 2.2, color if k < alarm else light)
            txt(x, base-29, k, ink if k == gold_step else muted, "mid", 10)
c.save()
write("pilot-example", "In a separate ProcessBench pilot, solution F1 was "
      + fmt(pair["4"]["pilot2a_processbench_f1"]) + " for the within-solution loss and "
      + fmt(pair["6"]["pilot2a_processbench_f1"]) + " for the cross-solution loss.")
