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
    if wave in future:
        future[wave].append((path.parent.name, x))
        continue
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
weights = dict(re.findall(r"STARTING (\w+) .*distill_w=([\d.]+)", Path("data/wave_de_launch.txt").read_text()))
assert set(weights) == {name for entries in future.values() for name, _ in entries}
rows = []
for seed in seeds[:2]:
    rows.append(["4B", seed, "L6", "--"] + [
        run(6, seed, ds=ds)[k] for ds in (PB, PR, "processbench") for k in (F, E, R)
    ])
for wave, entries in future.items():
    assert len(entries) == 3
    for name, x in entries:
        assert x["train_size"] == 2000
        rows.append([x["model"].split("-")[-1], x["seed"], x["loss_type"][:2],
                     weights[name] if float(weights[name]) else "--"] + [
            x["datasets"][ds][k] for ds in (PB, PR, "processbench") for k in (F, E, R)
        ])
table("extensions", ["Size", "Seed", "Loss", "$\\lambda$"] +
      [ds + " F1" if k == "F1" else k for ds in ("Full", "PRM", "Small") for k in ("F1", "Exact", "$R$")],
      sorted(rows))
nums = {}
extra = [x for entries in future.values() for _, x in entries]
nums["Total"] = len(runs) + len(extra)
(nums["LargeBatch"],) = {x["batch_solutions"] for _, x in future["C2"]}
nums["MinOld"] = min(x["datasets"][PB][R] for x in runs.values())
nums["MinNew"] = min(x["datasets"][PB][R] for x in extra)
nums["MinPr"] = min(x["datasets"][PR][R] for x in extra)
nums["MinLarge"] = min(x["datasets"][PB][R] for _, x in future["C2"])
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
gaps = [run(6, s)[F] - run(1, s)[F] for s in seeds]
nums["MinGain"], nums["MaxGain"] = min(gaps), max(gaps)
nums["EndGain"] = run(6, n=max(sizes))[F] - run(1, n=max(sizes))[F]
nums["RawOne"], nums["RawSix"], nums["AnySix"] = [
    run(l)[k]
    for l, k in [
        (1, "rawp_exact_acc"),
        (6, "rawp_exact_acc"),
        (6, "rawp_any_error_detect"),
    ]
]
# Frozen replay. The report build uses only the standard library and ReportLab.
import csv
from statistics import correlation

def read_risk(name):
    with Path("data/risk",name+".csv").open() as f:
        return list(csv.DictReader(f))

nums["RiskDraws"] = re.search(r"size=(\d+)",Path("src/risk/compare.py").read_text())[1]
alpha, beta = 10, 5
risk = [x for x in read_risk("risk") if x["ds"]==PB and x["grouped"]=="True" and int(x["beta"])==beta]
panel = [x for x in risk if int(x["alpha"])==alpha]
dev = {x["run"]:x for x in read_risk("dev")}
assert len(panel)==len(dev)==len(runs)+len(extra)
assert {x["run"] for x in panel}==set(dev)
nums.update(Alpha=alpha,Beta=beta,DevClean=panel[0]["nC"],DevErr=panel[0]["nU"])
def cells(l,a):
    items = [x for x in risk if x["run"].startswith("waveA_") and f"_L{l}_" in x["run"] and int(x["alpha"])==a]
    assert sorted(int(x["run"].split("_s")[-1]) for x in items)==sorted(seeds)
    return items

def riskmean(l,k):
    return mean(float(x[k]) for x in cells(l,alpha))

def violation(x):
    return float(x["fpr"])>int(x["alpha"]) or float(x["early"])>beta

assert all(float(x["fpr"])>beta for x in cells(6,beta))
assert not any(map(violation,cells(6,alpha)))
def interval(l):
    if l==4:
        rev, = [x for x in read_risk("bootstrap") if x["method"].startswith("L4_") and x["baseline"]=="L6_cross_margin" and x["metric"]=="exact"]
        return -float(rev["high"]),-float(rev["low"])
    row, = [x for x in read_risk("bootstrap") if x["method"]=="L6_cross_margin"
            and x["baseline"].startswith(f"L{l}_") and x["metric"]=="exact"]
    return float(row["low"]),float(row["high"])

assert interval(1)[0]>0 and interval(3)[0]<0<interval(3)[1]
rows=[]
for l in (1,3,4,6):
    delta=riskmean(6,"exact")-riskmean(l,"exact")
    ci="--"
    if l!=6:
        low,high=interval(l)
        ci=rf"${delta:.1f}\;[{low:.1f}, {high:.1f}]$"
    rows.append([f"L{l}",*[riskmean(l,k) for k in ("fpr","early","exact","oracle")],ci])
nums.update(RiskGain=riskmean(6,"exact")-riskmean(1,"exact"),RiskSix=riskmean(6,"exact"))
table("risk",["Loss","Clean alarm","Early","Exact","Oracle",r"L6 gain [95\% CI]"],rows)

def ranks(vals):
    return [sum(y<x for y in vals)+.5*vals.count(x) for x in vals]
def rho(k,target):
    v=[float(x[k] if k=="dev_proxy" else dev[x["run"]][k]) for x in panel]
    return correlation(ranks(v),ranks([float(x[target]) for x in panel]))
rows=[]
for key,label in (("auc","Step AUROC"),("solf1","SolF1"),("dispersion","T2/Feas"),("dev_proxy",r"Error score above cutoff")):
    rows.append([label,*[f"${rho(key,t):.2f}$" for t in ("exact","oracle")]])
table("proxy",["Dev statistic","Exact","Oracle"],rows)

other_rows=[]
for ds,label in ((PR,"PRM800K"),("processbench","Small PB")):
    for l in (1,3,4,6):
        sample=[x for x in read_risk("risk") if x["ds"]==ds and x["grouped"]=="True"
                and int(x["alpha"])==alpha and int(x["beta"])==beta
                and x["run"].startswith("waveA_") and f"_L{l}_" in x["run"]]
        assert sorted(int(x["run"].split("_s")[-1]) for x in sample)==sorted(seeds)
        other_rows.append([label,f"L{l}",mean(float(x["exact"]) for x in sample),
                           mean(float(x["oracle"]) for x in sample),sum(map(violation,sample))])
assert other_rows[1][2]>other_rows[3][2] and other_rows[1][3]<other_rows[3][3]
assert other_rows[1][4]==1 and other_rows[3][4]==0
table("risk_other",["Set","Loss","Exact","Oracle","Misses"],other_rows)
assert rho("dev_proxy","exact")>max(abs(rho(k,"exact")) for k in ("auc","solf1","dispersion"))
assert rho("dev_proxy","oracle")<rho("solf1","oracle")

followup = read_risk("followup")
code = Path("src/risk/objectives.py").read_text()
nums["DualStep"]=float(re.search(r"\+(\.\d+)\*gap",code)[1])
nums["DualTemp"]=float(re.search(r"stack\(g\)/(\.\d+)",code)[1])
nums.update(Follow=len(followup),AllRuns=nums["Total"]+len(followup),
            BankSize=re.search(r"maxlen=(\d+)", code)[1],
            Warmup=re.search(r"bank\)\)<(\d+)",code)[1],
            BankWeight=float(re.search(r"\+ (\.\d+)\*w",code)[1]),
            DualCap=int(re.search(r"min\((\d+)\.",code)[1]))
assert len(followup)==21 and "budgets = (.10,.05)" in code and (alpha,beta)==(10,5)
def follow_row(label, group):
    assert len(group)==3
    return [label,*[mean(float(r[k]) for r in group) for k in ("solf1","exact","fpr","early")],
            sum(not violation(r) for r in group)]
rows=[follow_row("L4",cells(4,alpha)),follow_row("L6",cells(6,alpha))]
for kind,label in [
    ("L4_bce01",rf"L4, BCE weight {nums['Lambda']}"),
    ("L6_bce02",rf"L6, BCE weight {nums['WithinWeight']}"),
    ("L6_hard","L6, hardest negative"),
    ("L7_bank","L7, quantile bank"),
    ("L7_noC",r"L7, omit $q_C$"),
    ("L7_noU",r"L7, omit $q_U$"),
    ("L7_dual","L7, primal--dual")]:
    cohort=[r for r in followup if r["loss"]==kind]
    assert sorted(int(r["seed"]) for r in cohort)==sorted(seeds)
    rows.append(follow_row(label,cohort))
    if kind in ("L7_bank","L7_dual"):
        nums["BankExact" if kind=="L7_bank" else "DualExact"]=rows[-1][2]
assert all(row[2]<rows[1][2] for row in rows[2:])
table("followup",["Objective","SolF1","Exact","Clean alarm","Early","Seeds meeting both"],rows)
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


# Selected traces. Subtract each run's dev cutoff to align the decision boundary.
pair = json.loads(Path("data/example.json").read_text())
assert [r["solution_id"] for r in pair["4"]["examples"]] == [
    r["solution_id"] for r in pair["6"]["examples"]
]
c = chart("shared-cutoff", 530, 311)
c.translate(0,77)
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
        font, size = "Times-Roman", 8 if sub else 11
        c.setFont(font, size)
        c.setFillColor(HexColor(color))
        c.drawString(x, y - 3 * sub, token)
        x += c.stringWidth(token, font, size)


txt(3, 221, "Where does the verifier stop?", ink, size=14)
box(270, 220, 10, 10, "#FDE8B3")
txt(285, 221, "First error")
stroke(360, 225, 378, 225, muted, 1.1, (3, 2))
txt(384, 221, "F1 cutoff")
stop_marker(461, 225, ink)
txt(472, 221, "First alarm")
stroke(2, 211, 527, 211, ink, 0.9)
stroke(2, 97, 527, 97, "#C8D0DA", 0.65)
txt(4, 195, "Worked examples", muted, size=11.5)
for j, (topic, given, wrong, fix) in enumerate(
    [
        (
            "Logarithms",
            "Let y = log|10| x.  Then log|x| (1/100) = −2/y.",
            "2y − log|x| (1/100) = 2y + 2y",
            "2y + 2/y",
        ),
        (
            "Ellipse",
            "Center (−1, 0), semiaxes 7 along x and 5 along y.",
            "Foci at (−1, 0) and (6, 0)",
            "Foci at (−1 ± 2√6, 0)",
        ),
    ]
):
    y = 174 - j * 94
    txt(4, y, "AB"[j] + "    " + topic, ink, size=12)
    txt(234, y, labels[j]["id"].upper(), muted, "right", 9)
    formula(4, y - 18, given)
    box(3, y - 42, 232, 18, "#FDE8B3")
    txt(8, y - 36, "Step 2", ink, size=10)
    formula(55, y - 36, wrong)
    txt(8, y - 56, "Fix", pine, size=10)
    formula(55, y - 56, fix, pine)
    txt(
        4,
        y - 72,
        ["The reciprocal disappears.", "The center is not a focus."][j],
        muted,
    )
for l, left, heading in [
    (4, 271, "L4   Within solution"),
    (6, 414, "L6   Across solutions"),
]:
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
        outcome = (
            "Correct"
            if alarm == gold_step
            else "Early"
            if alarm < gold_step
            else "Late"
        )
        base = 135 - 94 * j
        xs = [left + k * 32 for k in range(4)]
        ys = [base + v * 2.55 for v in scores]
        assert row["solution_id"].endswith(labels[j]["id"])
        assert gold_step == labels[j]["label"] + 1
        txt(left + 48, base + 38, f"{outcome} at step {alarm}", color, "mid", 11)
        box(xs[gold_step - 1] - 10, base - 31, 20, 63, "#FDE8B3")
        stroke(left - 11, base, left + 107, base, muted, 1, (3, 2))
        for k in range(1, len(xs)):
            active = k < alarm
            stroke(
                xs[k - 1],
                ys[k - 1],
                xs[k],
                ys[k],
                color if active else light,
                2.1 if active else 1.2,
            )
        for k, (x, y) in enumerate(zip(xs, ys), 1):
            if k == alarm:
                stop_marker(x, y, color)
            else:
                point(x, y, 2.7 if k < alarm else 2.2, color if k < alarm else light)
            txt(x, base - 29, k, ink if k == gold_step else muted, "mid", 10)
# Intersections in raw logit units, using the same scores as the traces.
c.translate(0,-77)
stroke(2,75,527,75,"#C8D0DA",.7)
txt(4,61,"Which cutoffs locate step 2?",ink,size=12)
txt(4,44,"Each bar gives the cutoffs that work for one solution.")
txt(4,26,"L4 has no overlap. L6 has a shared interval.")
txt(4,9,"The stricter L6 cutoff misses A.",rust)
for l,left in [(4,271),(6,414)]:
    def px(z):
        return left+(z+7)*6.55
    records=pair[str(l)]
    bounds=[r["step_scores"][:2] for r in records["examples"]]
    t=run(l)["threshold"]
    alt,=[float(x["threshold"]) for x in panel if x["run"]==records["run"]]
    assert (max(u for u,v in bounds)<min(v for u,v in bounds))==(l==6)
    assert [u<=alt<v for u,v in bounds]==[False,True]
    assert [u<=t<v for u,v in bounds]==([False,False] if l==4 else [True,True])
    for j,(u,v) in enumerate(bounds):
        y=42-19*j
        txt(left-5,y-3,"AB"[j],muted,"right")
        stroke(px(u),y,px(v),y,blue,3)
        point(px(u),y,3.2,blue)
        point(px(v),y,2.8,blue)
        point(px(v),y,1.6,"#FFFFFF")
    stroke(px(t),13,px(t),54,ink,1.3,(3,2))
    stroke(px(alt),13,px(alt),54,rust,1.6)
    txt(px(t),59,f"F1 {t:.2f}",ink,"mid",10)
    txt(px(alt),2,f"Risk {alt:.2f}",rust,"mid",10)
c.save()
write(
    "pilot-example",
    "In a separate ProcessBench pilot, solution F1 was "
    + fmt(pair["4"]["pilot2a_processbench_f1"])
    + " for the within-solution loss and "
    + fmt(pair["6"]["pilot2a_processbench_f1"])
    + " for the cross-solution loss.",
)

# Waterfalls share a scale. Changing cutoffs affects T3 only.
grid = "#D8E0E6"
slate = "#4B617B"

def signed(value):
    return f"{value:+.1f}".replace("-", "−")

c = chart("decomposition", 530, 181)
for left, loss, title in [
    (0, 4, "L4   Within solution"),
    (179, 3, "L3   Pooled ranking"),
    (358, 6, "L6   Across solutions"),
]:
    parts = [avg(1, k) - avg(loss, k) for k in (I, D, T)]
    net = avg(loss, E) - avg(1, E)
    assert abs(sum(parts) - net) < 1e-8
    txt(left + 86, 167, title, align="mid", size=12)
    txt(left + 86, 151, "F1 cutoff", muted, "mid", 10)
    y0=78
    stroke(left+4,y0,left+168,y0,muted,.85)
    total=0
    for j,(name,value) in enumerate(zip(("T1","T2","T3","Exact"),[*parts,net])):
        x=left+22+42*j
        start=y0 if j==3 else y0+total*6.4
        end=start+value*6.4
        color=(pine if value>0 else rust) if j<3 else ink
        if j<3:
            stroke(x+13,end,x+29,end,muted,.8,(2,2))
            total+=value
        box(x-13,min(start,end),26,abs(end-start),color)
        ty=max(start,end)+5 if j<2 or (j==3 and net>=0) else min(start,end)-12
        txt(x,ty,signed(value),color,"mid",11)
        txt(x,29,name,ink,"mid",10)
    box(left+2,1,168,20,"#EDF3F6")
    txt(left+9,7,"Risk cutoff",muted)
    txt(left+148,7,signed(riskmean(loss,"exact")-riskmean(1,"exact")),ink,"mid",11)
for x in (175,354):
    stroke(x,2,x,179,grid,.7)
c.save()

# Connect only matched seeds. Labels are placed on the outside of each line.
c = chart("scaling", 530, 185)
for offset, k, title, low in [(0, F, "Solution F1", 55), (278, R, "T2/Feas (%)", 28)]:
    txt(offset + 3, 170, title, size=12)
    txt(
        offset + 248,
        170,
        "Higher is better" if k == F else "Lower is better",
        muted,
        "right",
    )
    xs = [offset + 33, offset + 125, offset + 217]
    for x, n in zip(xs, sizes):
        stroke(x, 32, x, 150, grid, 0.65)
        txt(x, 16, f"{n:,}", muted, "mid")
    txt(offset + 125, 2, "Training solutions", muted, "mid")
    for loss, col in [(1, slate), (6, pine)]:
        values = [run(loss, n=n)[k] for n in sizes]
        ys = [39 + 7 * (v - low) for v in values]
        for i in range(2):
            stroke(
                xs[i],
                ys[i],
                xs[i + 1],
                ys[i + 1],
                col,
                1.6 if loss == 1 else 2.3,
                (4, 3) if loss == 1 else (),
            )
        for i, (x, y, v) in enumerate(zip(xs, ys, values)):
            if loss == 1:
                box(x - 3.1, y - 3.1, 6.2, 6.2, col)
            else:
                point(x, y, 4, col)
                point(x, y, 2, "#FFFFFF")
            above = v > run(7 - loss, n=sizes[i])[k]
            txt(
                x,
                y + (8 if above else -15),
                ("L%d   " % loss if i == 0 else "") + fmt(v),
                col,
                "mid",
                11,
            )
stroke(265, 2, 265, 182, grid, 0.7)
c.save()

# Each row answers whether the same model improved relative to its BCE control.
c = chart("families", 530, 155)
txt(2, 141, "Change from BCE to cross-solution training", size=12)
txt(527, 141, "L6 minus L1, in points", muted, "right")
for i, (k, title) in enumerate(
    [(E, "Exact"), (C, "CleanAcc"), (F, "Solution F1"), (R, "T2/Feas")]
):
    x = [132, 238, 343, 462][i]
    txt(x + 15, 115, title, ink, "mid", 11)
    txt(
        x + 15,
        101,
        "Lower is better" if k == R else "Higher is better",
        muted,
        "mid",
        9,
    )
    stroke(x, 6, x, 90, muted, 0.7)
    for j, (family, name) in enumerate(
        zip("QMG", ("Qwen3.5-4B", "Qwen2.5-Math-7B", "Gemma-3-4B"))
    ):
        y = 78 - j * 30
        if not i:
            txt(2, y - 3, name, ink, size=10)
        delta = run(6, b=family)[k] - run(1, b=family)[k]
        col = pine if (delta > 0) == (k != R) else rust
        end = x + delta * 2.3
        box(min(x, end), y - 4.5, abs(end - x), 9, col)
        txt(
            end + (4 if delta > 0 else -4),
            y - 3.5,
            signed(delta),
            col,
            "left" if delta > 0 else "right",
            10,
        )
c.save()

# Each column shows the same targets. Horizontal jitter separates matched seeds.
c=chart("risk",506,168)
txt(5,154,"Exact (%)")
point(133,157,3,pine)
txt(141,154,"Both targets met")
def cross(x,y):
    for s in (-1,1):
        stroke(x-3,y-s*3,x+3,y+s*3,rust,1.65)
cross(239,157)
txt(247,154,"Target exceeded")
stroke(344,157,362,157,ink,2)
txt(370,154,"Mean over seeds")
for j,(l,title) in enumerate([(1,"L1  BCE"),(3,"L3  Pooled"),(4,"L4  Within"),(6,"L6  Cross")]):
    x=29+120*j
    txt(x+54,135,title,ink,"mid",11)
    def ypos(t):
        return 34+t*1.84
    for val in range(0,51,10):
        y=ypos(val)
        stroke(x,y,x+109,y,"#CFD9DE",.55)
        if j==0:
            txt(x-6,y-3.5,val,muted,"right")
    prev=None
    for k,a in enumerate(sorted({int(x["alpha"]) for x in risk})):
        group=cells(l,a)
        xx=x+10+(a-5)*3.6
        yy=ypos(mean(float(r["exact"]) for r in group))
        txt(xx,20,a,muted,"mid")
        if prev:
            stroke(*prev,xx,yy,ink,1.5)
        prev=(xx,yy)
        for dx,r in zip((-5,0,5),group):
            val=float(r["exact"])
            assert 0<=val<=50
            y=ypos(val)
            if violation(r):
                cross(xx+dx,y)
            else:
                point(xx+dx,y,2.9,pine)
txt(253,3,"Target false alarm rate on clean solutions (%)",ink,"mid")
c.save()

# Paired comparisons from the frozen replay.
import csv
def focus(name):
    with open("data/focus/"+name+".csv") as f:
        return list(csv.DictReader(f))

diffs={(r['ds'],r['contrast'],r['metric']):tuple(float(r[k]) for k in ('point','low','high'))
       for r in focus('contrasts')}
score_rows=focus('scores')
bridge_rows=focus('bridge')
def avg(rows,ds,l,key):
    cells=[r for r in rows if r['ds']==ds and r['loss']==l]
    assert sorted(int(r['seed']) for r in cells)==[42,1337,2026]
    return mean(float(r[key]) for r in cells)

lines=[r'\begin{tabular}{llrrrrrrr}\toprule',
       r'Set & Loss & $\eta_U$ & $\eta_C$ & Bound & $H^*$ & Dev & $B$ & $J$\\\midrule']
for ds,label in [(PB,'Full PB'),(PR,'PRM800K')]:
    for l in ['1','4_bce01','3','6']:
        vals=[100*avg(bridge_rows,ds,l,k) for k in ('eta_u','eta_c','lower')]
        vals+=[avg(score_rows,ds,l,k) for k in ('oracle','solf1','upper','joint_cost')]
        assert vals[2]<=vals[3] and abs(vals[3]+vals[-1]-vals[-2])<1e-6
        lines.append(' & '.join([label if l=='1' else '',r'L4 ($0.1$)' if '_' in l else 'L'+l]+[f'{v:.1f}' for v in vals])+r'\\')
    if ds==PB: lines.append(r'\midrule')
Path('tables/bridge.tex').write_text('\n'.join(lines+[r'\bottomrule\end{tabular}'])+'\n')
with open('tables/values.tex','a') as out:
    for name,key in [('UpperGain','upper'),('JointChange','joint_cost')]:
        v,lo,hi=diffs[PB,'L6-L3',key]
        out.write('\n'+r'\newcommand{\res'+name+'}{$'+f'{v:+.2f}$ $[{lo:.2f}, {hi:.2f}]$'+'}\n')
c=chart('paired',490,167)
for offset,ds,name in [(0,PB,'Full ProcessBench'),(230,PR,'PRM800K')]:
    txt(146+offset,154,name,ink,'mid')
    def xx(v):
        return offset+99+6*v
    for tick in [-4,0,4,8,12,16,20]:
        stroke(xx(tick),21,xx(tick),143,ink if tick==0 else '#D1DBDE',.8)
        txt(xx(tick),7,str(tick),ink,'mid')
    for j,(pair,metric,title) in enumerate([
        ('L6-L4_bce01','solf1','L4 (0.1)'),('L6_bce02-L4','solf1','L4 (0.2)'),
        ('L6-L1','solf1','BCE'),('L6-L3','solf1','L3'),('L6-L3','oracle','L3 oracle')]):
        y=132-j*25
        v,lo,hi=diffs[ds,pair,metric]
        col=rust if j==4 else blue
        if not offset: txt(1,y-3,title,col)
        stroke(xx(lo),y,xx(hi),y,col,1.5)
        for end in (lo,hi): stroke(xx(end),y-3,xx(end),y+3,col,1)
        if j==4: box(xx(v)-3,y-3,6,6,col)
        else:
            c.setFillColor(HexColor(col))
            c.circle(xx(v),y,3.2,fill=1,stroke=0)
        txt(offset+253,y-3,f'{v:+.2f}',col,"right")
c.save()
with open('tables/values.tex','a') as out:
    draws=json.loads(Path('data/focus/design.json').read_text())['paired_draws']
    out.write(r'\newcommand{\resReplayDraws}{'+f'{draws:,}'+'}\n')
lengths=focus('lengths')
lines=[r'\begin{tabular}{llrrrrrrrr}\toprule',
       r'& & &\multicolumn{3}{c}{Short}&\multicolumn{3}{c}{Long}&\\',
       r'Set & Group & Split & $n$ & L3 & L6 & $n$ & L3 & L6 & Empty\\\midrule']
for ds,label in [(PB,'Full PB'),(PR,'PRM800K')]:
    for kind in ['clean','prefix']:
        subset=[x for x in lengths if x['ds']==ds and x['subset']=='ALL' and x['kind']==kind]
        limit,={x['limit'] for x in subset}
        row=[label if kind=='clean' else '',kind.capitalize(),limit]
        for band in ('short','long','empty'):
            cells=[x for x in subset if x['band']==band]
            if not cells:
                assert band=='empty' and kind=='clean'
                row.append('--')
                continue
            n,={x['n'] for x in cells}
            row.append(n)
            for l in ('3','6'):
                matched=[x for x in cells if x['loss']==l]
                assert len(matched)==3
                rate=mean(float(x['alarm']) for x in matched)
                if band=='empty': assert rate==0
                else: row.append(f'{rate:.1f}')
        lines.append(' & '.join(row)+r'\\')
Path('tables/lengths.tex').write_text('\n'.join(lines+[r'\bottomrule\end{tabular}'])+'\n')

# Main figures. Synthetic examples and archived observations have separate sources.
import math
navy,teal,orange,slate='#142F44','#007568','#B3451D','#415C70'
grid,ice,mint,peach='#CDD9DF','#EFF4F7','#D9F0E9','#FCE8D9'
def label(x,y,s,col=navy,align='left',size=10):
    c.setFont('Helvetica',size)
    c.setFillColor(HexColor(col))
    {'left':c.drawString,'mid':c.drawCentredString,'right':c.drawRightString}[align](x,y,str(s))

def panel(x,y,letter,title):
    box(x,y-3,14,14,navy)
    label(x+7,y,letter,'#FFFFFF','mid')
    label(x+20,y,title,navy,size=11)

def dot(x,y,col,open_end=False):
    point(x,y,3.7,col)
    if open_end: point(x,y,2.2,'#FFFFFF')

def triangle(x,y,col):
    p=c.beginPath()
    p.moveTo(x-4,y-3)
    p.lineTo(x+4,y-3)
    p.lineTo(x,y+4)
    p.close()
    c.setFillColor(HexColor(col))
    c.drawPath(p,fill=1,stroke=0)

c=chart('stopping',482,246)
panel(1,231,'a','Three two-step solutions')
panel(246,231,'b','Cutoffs that give the correct decision')
X=lambda t: 345+24*t
for t in range(-3,6):
    stroke(X(t),126,X(t),211,grid,.65)
    label(X(t),113,t,slate,'mid')
for i,(name,l1,l2,start,end) in enumerate([
    ('A   Logarithms','Subtract -2/y from 2y.','Step 2: 2y + 2y instead of 2y + 2/y.',-3,-1),
    ('B   Ellipse','Distance sum = 14','Step 2: Takes the center as a focus.',2,4),
    ('C   Linear equation','2x + 3 = 11 gives 2x = 8.','Step 2: x = 4. Both steps are valid.',1,None)]):
    y=195-31*i
    label(2,y+5,name)
    label(112,y+5,l1,slate,size=9)
    label(2,y-7,l2,orange if i<2 else teal)
    label(249,y-3,'ABC'[i],slate)
    stop=X(end) if end else 472
    stroke(X(start),y,stop,y,teal,4)
    dot(X(start),y,teal)
    if end: dot(stop,y,teal,True)
    else:
        stroke(466,y+5,473,y,teal,2)
        stroke(466,y-5,473,y,teal,2)
stroke(X(0),124,X(0),210,orange,1.3,(3,2))
label(X(0),214,'t = 0',orange,'mid')
stroke(1,104,481,104,grid)
panel(1,86,'c','Which valid steps compete with the first error in A?')
for x,h in [(165,'A: step 1'),(252,'B: step 1'),(365,'C: steps 1 and 2')]:
    label(x,67,h,slate,'mid')
for i,(name,vals) in enumerate([('L4   Within A',['-3','omitted','omitted']),
                                 ('L3   All steps',['-3','+2','+0.5       and       +1']),
                                 ('L6   Group maxima',['-3','+2','smooth max = 1.005'])]):
    y=49-20*i
    label(2,y,name)
    for j,(x,w,val) in enumerate(zip([165,252,365],[82,82,134],vals)):
        col=ice if val=='omitted' else (peach if j else mint)
        box(x-w/2,y-4,w,16,col)
        label(x,y,val,slate if val=='omitted' else (orange if j else teal),'mid')
c.save()

c=chart('dilution',484,205)
c.translate(0,5)
panel(1,185,'a','Only the last step differs')
panel(213,185,'b','Step ranking improves while SolF1 stays at zero')
toy=focus('toy')
for j,(name,last) in enumerate([('Flawed','Error: 1'),('Clean','Valid: 2')]):
    y=151-26*j
    label(1,y,name)
    box(46,y-5,82,18,ice)
    label(87,y,'m valid at -m',slate,'mid')
    box(131,y-5,66,18,peach if j==0 else mint)
    label(164,y,last,orange if j==0 else teal,'mid')
label(1,101,'Detect the error: t < 1',orange)
label(1,87,'Keep clean: t at least 2',teal)
def toyx(row):return 246+52*math.log10(float(row['m']))
for h in (0,50,100):
    y=105+.60*h
    stroke(243,y,459,y,grid,.8)
    label(239,y-3,str(h)+'%',slate,'right',9)
for key,col in [('auc',teal),('oracle',orange)]:
    pts=[(toyx(r),105+60*float(r[key])) for r in toy]
    for (x,y),(u,v) in zip(pts,pts[1:]):stroke(x,y,u,v,col,1.6)
    for x,y in pts:dot(x,y,col,key=='oracle')
label(351,148,'Step AUROC',teal,'mid')
label(351,114,'Best SolF1',orange,'mid')
for r in toy: label(toyx(r),90,f"{int(r['m']):,}",slate,'mid',9)
stroke(1,77,481,77,grid)
panel(1,59,'c','Training loss as the number of easy steps grows')
for j,(key,title) in enumerate([('m','Easy steps'),('L1','BCE'),('L3','Pooled'),('uniform_solution','Balanced'),('L6','Extremal')]):
    x=[42,134,225,324,435][j]
    if j==4:box(390,0,90,49,mint)
    label(x,38,title,teal if j==4 else slate,'mid')
    for k,row in enumerate(toy[::2]):
        val=float(row[key])
        label(x,25-k*12,f'{val:,.0f}' if not j else f'{val:.4f}',teal if j==4 else navy,'mid')
c.save()

c=chart('envelope',484,206)
c.translate(0,4)
panel(1,187,'a','A sharp lower bound')
panel(244,187,'b','How much slack remains on real scores?')
label(1,166,'Best SolF1 (%)',slate)
def bound(v):
    b=min(1,math.sqrt(2*v))
    return 2*(1-b)/(2-b)
X=lambda v: 26+316*v
Y=lambda h: 34+120*h
for a in [0,.25,.50,.75,1]:
    stroke(X(0),Y(a),X(.62),Y(a),grid,.6)
    label(20,Y(a)-3,round(100*a),slate,'right',9)
for a in [0,.1,.2,.3,.4,.5,.6]:
    label(X(a),19,f'{a:.1f}',slate,'mid',9)
pts=[(X(v/1000),Y(bound(v/1000))) for v in range(621)]
p=c.beginPath()
p.moveTo(*pts[0])
for x,y in pts:p.lineTo(x,y)
p.lineTo(X(.62),Y(1))
p.close()
c.setFillColor(HexColor('#E8F4F0'))
c.drawPath(p,fill=1,stroke=0)
for (x,y),(u,v) in zip(pts,pts[1:]):stroke(x,y,u,v,teal,1.4)
construction_n=100
with open('tables/values.tex','a') as out:
    out.write(r'\newcommand{\resConstructionN}{'+str(construction_n)+'}\n')
for r in range(10,construction_n,10):
    v=r*(r+1)/(2*construction_n**2)
    h=2*(1-r/construction_n)/(2-r/construction_n)
    assert h>=bound(v)-1e-8
    dot(X(v),Y(h),teal,True)
for row in bridge_rows:
    if row['loss'] in ('1','3','4','6'):
        x,y=X(float(row['eta'])),Y(float(row['oracle']))
        if row['ds']==PB: point(x,y,2.5,navy)
        else: triangle(x,y,orange)
label(147,137,'Above the bound',teal,'mid')
label(34,48,'Excluded',slate)
label(124,3,'Sum of violation rates',slate,'mid')
dot(254,169,teal,True)
label(263,166,'Mean bound',teal)
box(351,166,6,6,navy)
label(364,166,'Mean best SolF1')
R=lambda v:312+2.03*v
for h in [0,20,40,60,80]:
    stroke(R(h),29,R(h),148,grid,.7)
    label(R(h),16,h,slate,'mid',9)
for j,(ds,title,col) in enumerate([(PB,'Full PB',navy),(PR,'PRM800K',orange)]):
    y=149-j*66
    if j: triangle(252,y+3,col)
    else: point(252,y+3,3,col)
    label(261,y,title,col)
    for i,l in enumerate(('1','4','3','6')):
        yy=y-11-i*12
        a,b=[100*avg(bridge_rows,ds,l,k) for k in ('lower','oracle')]
        label(292,yy-3,'L'+l,slate,'right',9)
        stroke(R(a),yy,R(b),yy,slate,1)
        dot(R(a),yy,teal,True)
        box(R(b)-2.8,yy-2.8,5.6,5.6,navy)
label(393,2,'SolF1 (%)',slate,'mid')
c.save()

from rq_tables import render as render_rq
render_rq()

from e3_tables import render as render_e3
render_e3()

from review_panels import draw as draw_review
draw_review()

from e4_tables import render as render_e4
render_e4()

from paper_v13 import render as render_v13
render_v13()
