"""Build the ACL tables and vector graphics from archived, unrounded summaries."""

from pathlib import Path
import csv, math, json
from statistics import mean
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

D, T, F = (Path(x) / "v13" for x in ("data", "tables", "figures"))


def rows(name):
    with (D / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def one(rs, **kw):
    matches = [r for r in rs if all(r[k] == v for k, v in kw.items())]
    assert len(matches) == 1, (kw, len(matches))
    return matches[0]


def read(name):
    return json.loads((D / (name + ".json")).read_text())


def f(r, k):
    return float(r[k])


def sign(x):
    return f"{x:+.3f}" if 0 < abs(x) < .005 else f"{x:+.2f}"


def tex(x):
    return "$" + sign(x) + "$"


def ci(r, l="low", u="high"):
    return "$[" + sign(f(r, l)) + ", " + sign(f(r, u)) + "]$"


def write(n, lines):
    (T / (n + ".tex")).write_text(
        "% Generated from data/v13 by paper_v13.py\n" + "\n".join(lines) + "\n"
    )


def table(n, cols, header, body):
    write(
        n,
        [
            r"\begin{tabular}{@{}" + cols + r"@{}}",
            r"\toprule",
            header + r"\\",
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}",
        ],
    )


def row(*cols):
    return " & ".join(cols) + r"\\"


families = {"qwen": "Qwen 4B", "gemma": "Gemma 4B", "qwen9": "Qwen 9B"}
sources = {"pb": "ProcessBench", "base": "PRM800K"}
cells = [(d, m) for d in sources for m in families]


def short(d):
    return "PB" if d == "pb" else "PRM"


def ref(d, m, k="global", s="all"):
    original = one(refits, data=d, model=m, rule=k, subset=s, control="A_mean")
    metric = "change" if k=="change" else k+("_E0" if s=="first" else "_E")+"_AM"
    a=stat(d,m,metric)
    assert abs(f(original,"delta")-f(a,"estimate"))<1e-7
    return dict(original,low=a["lo"],high=a["hi"])


def match(d, m, k="global"):
    return one(matches, data=d, model=m, rule=k, subset="all", control="A_mean")


def stat(d,m,key):
    return stats[d,m,key]

stats={(r['data'],r['model'],r['metric']):r for r in rows('uncertainty')+rows('roc')}
def extra_tables():
    for name,cols,header,keys in [
        ("alarmsCI","llrrr",r"Data & Backbone & Step 1 & Steps 2--5 & Steps 6+",['global_alarm0_AM','global_alarm1_AM','global_alarm2_AM']),
        ("thresholds","llrrrr",r"Data & Backbone & Original minus refit & Common target vs. own & Target movement & Residual",
        ['E0_reset','E0_matched_vs_own','E0_move','E0_residual']),
]:
        body=[]
        for d,m in cells:
            if (d,m)==('base','qwen'):body.append(r"\midrule")
            vals=[]
            for key in keys:
                a=stat(d,m,key)
                vals.append("$"+sign(f(a,'estimate'))+r"\;["+sign(f(a,'lo'))+", "+sign(f(a,'hi'))+"]$")
            body.append(row(short(d) if m=='qwen' else '',families[m],*vals))
        table(name,cols,header,body)
    def interval(a,key="estimate",lo="lo",hi="hi"):
        return "$"+sign(f(a,key))+r"\;["+sign(f(a,lo))+", "+sign(f(a,hi))+"]$"
    for name,metrics,head in [
        ('ranges',['exact','band','area'],'Exact at Q85 & Mean, 80--90 & Mean, 0--100'),
        ('auxiliary',['auc','hit','blocked'],'Matched AUROC & Hit & Blocked')]:
        body=[]
        for d,m in cells:
            if m=="qwen" and d=="base":body.append(r"\midrule")
            for ctrl in ("A_mean","BCE"):
                a=[one(rows("intervals"),data=d,model=m,control=ctrl,metric=k) for k in metrics]
                body.append(row(short(d) if m=="qwen" and ctrl=="A_mean" else "",
                                families[m] if ctrl=="A_mean" else "", "Mean" if ctrl=="A_mean" else "BCE",
                                *(interval(z) for z in a)))
        table(name,"lllrrr","Data & Backbone & Control & "+head,body)
    body=[]
    for d,m in cells:
        if (d,m)==("base","qwen"):body.append(r"\midrule")
        for refname,label in [('A','Max'),('M','Mean'),('mid','Average')]:
            a=one(rows("hazard"),data=d,model=m,bands="10",denominator="risk",reference=refname)
            body.append(row(short(d) if m=="qwen" and refname=="A" else "",
                            families[m] if refname=="A" else "",label,
                            interval(a,'exact','exact_lo','exact_hi'),interval(a,'clean','clean_lo','clean_hi'),
                            tex(f(a,'hit')),tex(f(a,'blocked'))))
    table("transfer","lllrrrr",r"Data & Backbone & Target & $\Delta$Exact & $\Delta K$ & $\Delta$Hit & $\Delta$Blocked",body)
    body=[]
    for d,m in cells:
        if (d,m)==("base","qwen"):body.append(r"\midrule")
        a=[one(rows("hazard"),data=d,model=m,bands=g,denominator=den,reference="mid")
           for den in ['all','risk'] for g in ['3','10']]
        diff=one(rows("paired"),data=d,model=m,bands="10",denominator="risk",reference="mid")
        body.append(row(short(d) if m=="qwen" else "",families[m],*(tex(f(z,"exact")) for z in a),
                        interval(diff,'resolution_exact','resolution_exact_lo','resolution_exact_hi')))
    table("calcheck","llrrrrr",r"Data & Backbone & \multicolumn{2}{c}{All clean} & \multicolumn{2}{c}{At risk} & At risk, ten minus three\\\cmidrule(lr){3-4}\cmidrule(lr){5-6} & & Three & Ten & Three & Ten & Paired change",body)
    body=[]
    for d,m in cells:
        if (d,m)==('base','qwen'):body.append(r"\midrule")
        rates=[f"{f(stat(d,m,'global_'+a+'_'+b),'estimate'):.2f}" for a in ('alarm0','alarm1','alarm2','E0') for b in 'MA']
        body.append(row(short(d) if m=='qwen' else '',families[m],*rates))
    table("absolute","llrrrrrrrr",r"Data & Backbone & \multicolumn{2}{c}{Step 1} & \multicolumn{2}{c}{Steps 2--5} & \multicolumn{2}{c}{Steps 6+} & \multicolumn{2}{c}{First-step Exact}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}\cmidrule(l){9-10} & & Mean & Max & Mean & Max & Mean & Max & Mean & Max",body)
    body=[]
    for d,m in cells:
        a=sorted((r for r in rows("sensitivity") if r['data']==d and r['model']==m),key=lambda z:int(z['Q']))
        body.append(row(short(d) if m=='qwen' else '',families[m],*(tex(f(r,'E0_change')) for r in a)))
    table("sweep","llrrrrr","Data & Backbone & Q75 & Q80 & Q85 & Q90 & Q95",body)

def sens(w, v):
    """Minimum TV to reach a tie by changing only the position mixture."""
    assert abs(sum(w) - 1) < 1e-9
    gap = sum(x * y for x, y in zip(w, v))
    assert gap > 0
    lo = min(v)
    if lo > 0:
        return None
    moved = 0.0
    for val, mass in sorted(zip(v, w), reverse=True):
        if val == lo:
            break
        x = min(mass, gap / (val - lo))
        moved += x
        gap -= x * (val - lo)
        if gap < 1e-9:
            return moved
    raise AssertionError


refits, matches = rows("refit"), rows("matched")
toy = read("review_checks")["two_step"]


def tables():
    counts = read("counts")
    grad = [
        f(r, "total_A") / f(r, "total_mean")
        for r in rows("gradient")
        if r["minlen"] == "6"
    ]
    support = rows("support")
    design, scores, e5 = read("design"), rows("e5_scores"), read("e5")
    effects = rows("effects4") + rows("effects9")
    grid = rows("grid")
    positions = rows("position")
    bands, contrasts, overall = rows("bands"), rows("contrasts"), rows("overall")
    runs = rows("runs")
    assert (
        len(runs) == 180
        and len({(r["model"], r["arm"], r["seed"]) for r in runs}) == 90
    )
    assert all(abs(f(r, "hit") - f(r, "blocked") - f(r, "exact")) < 1e-8 for r in runs)
    body = []
    for m in design["models"]:
        for arm in ("BCE", "A", "B"):
            rs = [
                r
                for r in scores
                if r["model"] == m and r["arm"] == arm and r["rule"] == "zero"
            ]
            assert len(rs) == 10
            if arm == "B":
                continue
            effects0 = [mean(f(r, k) for r in rs) for k in ("Exact", "CleanAcc", "H")]
            if arm == "BCE":
                base = effects0
        r = e5[m]["A-BCE"]
        assert (
            abs(effects0[2] - base[2] - r["delta"]) < 1e-9
            and r["lower"] < 0 < r["upper"]
        )
        body.append(
            row(
                families[m],
                *(f"{v:.2f}" for v in base + effects0),
                tex(r["delta"]),
                ci(r, "lower", "upper"),
            )
        )
    table(
        "primary",
        "lrrrrrrrr",
        r"Backbone & \multicolumn{3}{c}{Step BCE} & \multicolumn{3}{c}{Smooth max} & \multicolumn{2}{c}{Smooth max minus BCE}\\ \cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(l){8-9} & Exact & Clean & SolF1 & Exact & Clean & SolF1 & $\Delta$SolF1 & 95\% interval",
        body,
    )
    eff = []
    comparison = []
    mix = []
    diagnosis = []
    res = []
    baselines = []
    for d, m in cells:
        key = dict(data=d, family=m)
        if d == "base" and m == "qwen":
            for body in (eff, comparison, mix, diagnosis, res, baselines):
                body.append(r"\midrule")

        def effect(metric):
            return one(effects, **key, metric=metric, contrast="A-A_mean")

        b, z, dev = map(effect, ("zero_balanced_H", "zero_raw_H", "dev_raw_H"))
        tag = short(d) if m == "qwen" else ""
        eff.append(
            row(
                tag,
                families[m],
                tex(f(b, "delta")),
                ci(b, "lo", "hi"),
                tex(f(z, "delta")),
                tex(f(dev, "delta")),
                ci(dev, "lo", "hi"),
            )
        )
        rr = [
            one(positions, data=d, model=m, band=k, control="A_mean")
            for k in ("1", "2-5", "6+")
        ]
        w, v = ([f(r, a) for r in rr] for a in ("share", "exact"))
        radius = sens(w, v)
        assert abs(sum(x * y for x, y in zip(w, v)) - f(ref(d, m), "delta")) < 1e-7
        mix.append(
            row(
                tag,
                families[m],
                *(tex(j) for j in v),
                tex(f(ref(d, m), "delta")),
                ("---" if radius is None else f"{100 * radius:.1f}"),
            )
        )
        for c in ("A_mean", "BCE"):
            old = one(contrasts, **key, control=c)
            area = one(bands, **key, control=c)
            q = one(overall, data=d, model=m, control=c)
            assert abs(f(old, "integrated_E") - f(area, "q0_100")) < 1e-8
            assert f(area, "q80_90") > 0 > f(area, "q0_100")
            assert f(q, "hit") > 0 and f(q, "blocked") > 0
            assert abs(f(q, "exact") - f(old, "E")) < 1e-8
            line = [
                tex(f(old, "hazard_len")),
                tex(f(q, "hit")),
                tex(f(q, "blocked")),
                tex(f(q, "exact")),
                tex(f(area, "q80_90")),
                tex(f(area, "q0_100")),
            ]
            (comparison if c == "A_mean" else baselines).append(
                row(tag, families[m], *line)
            )
        r, s = match(d, m), match(d, m, "midpoint")
        diagnosis.append(
            row(
                tag,
                families[m],
                *(
                    f"{f(r, k):.2f}"
                    for k in ("K_control", "K_A", "exact_control", "exact_A")
                ),
                *(tex(f(r, k)) for k in ("alarm0", "alarm1", "alarm2")),
            )
        )
        t = ref(d, m, "change", "first")
        u = ref(d, m, "midpoint", "first")
        a = ref(d, m, "midpoint")
        assert f(t, "high") < 0 and f(u, "low") < 0 < f(u, "high")
        res.append(
            row(
                tag,
                families[m],
                tex(f(t, "delta")),
                ci(t),
                tex(f(u, "delta")),
                ci(u),
                tex(f(a, "delta")),
                ci(a),
            )
        )
    table(
        "fixed",
        "llrrrrr",
        r"Data & Backbone & $\Delta H_{\rm bal}(0)$ & 95\% interval & $\Delta H(0)$ & $\Delta H(t_d)$ & 95\% interval",
        eff,
    )
    for n, body in [("curves", comparison), ("bce", baselines)]:
        table(
            n,
            "llrrrrrr",
            r"Data & Backbone & AUROC & Hit & Blocked & Exact & Mean, 80--90 & Mean, 0--100",
            body,
        )
    table(
        "alarm",
        "llrrrrrrr",
        r"Data & Backbone & \multicolumn{2}{c}{Clean (\%)} & \multicolumn{2}{c}{Exact (\%)} & \multicolumn{3}{c}{$\Delta$ first false alarm (pp)}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-9} & & Mean & Max & Mean & Max & Step 1 & 2--5 & 6+",
        diagnosis,
    )
    table(
        "mix",
        "llrrrrr",
        r"Data & Backbone & Step 1 & Steps 2--5 & Steps 6+ & All & TV to tie (\%)",
        mix,
    )
    table(
        "refit",
        "llrrrrrr",
        r"Data & Backbone & \multicolumn{2}{c}{Change at step 1} & \multicolumn{2}{c}{Matched, step 1} & \multicolumn{2}{c}{Matched, all errors}\\\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(l){7-8} & & Est. & 95\% range & Est. & 95\% range & Est. & 95\% range",
        res,
    )
    targets = sorted({int(r["Q"]) for r in rows("sensitivity")})
    assert len(targets) == 5 and all(f(r, "E0_change") < 0 for r in rows("sensitivity"))
    assert all(
        f(one(rows("sensitivity"), data=d, model=m, Q=str(q)), "E0_change") < 0
        for d, m in cells
        for q in targets
    )
    vcounts = {
        name: one(positions, data=d, model="qwen", control="A_mean", band="1")[
            "solutions"
        ]
        for d, name in [("pb", "FirstPB"), ("base", "FirstPRM")]
    }
    first = [f(ref(d, m, "global", "first"), "delta") for d, m in cells]
    post = [f(ref(d, m, "midpoint", "first"), "delta") for d, m in cells]

    def mx(keys):
        return max(abs(f(match(d, m, "midpoint"), k)) for d, m in cells for k in keys)

    ex = toy["results"]["A"]["delta_pp"]
    assert len(contrasts) == 12 and sum(f(r, "E") > 0 for r in contrasts) == 11
    assert sum(f(r, "hazard_len") < 0 for r in contrasts) == 10
    assert all(
        abs(
            f(one(grid, data=d, family=m, arm="A", percentile="85"), "Exact")
            - f(match(d, m), "exact_A")
        )
        < 1e-6
        for d, m in cells
    )
    pilot=read("pilot")
    ex16=read("example")
    interp=rows("interpolation")
    gem=one(rows("hazard"),data='pb',model='gemma',reference='mid',bands='10',denominator='risk')
    v = {
        **vcounts,
        "PilotN":pilot['n'],"PilotProblems":pilot['problems'],"PilotDisagree":pilot['disagree'],
        "PilotAffected":pilot['affected'],"PilotClean":pilot['match1']['clean'],
        "PilotError":pilot['match0']['error']+pilot['match1']['error'],
        "PilotMasked":pilot['match1']['error'],
        "PilotLine":pilot['line']['agree'],"PilotBinary":pilot['binary']['agree'],
        "PilotLinePct":f"{pilot['line']['pct']:.0f}","PilotBinaryPct":f"{pilot['binary']['pct']:.1f}",
        "PilotLineK":f"{pilot['line']['kappa']:.3f}","PilotBinaryK":f"{pilot['binary']['kappa']:.3f}",
        "MoveMin":min(f(stat(d,m,"E0_move"),"estimate") for d,m in cells),
        "MoveMax":max(f(stat(d,m,"E0_move"),"estimate") for d,m in cells),
        "MixMin":min(-f(r,"first_rounding") for r in interp),
        "MixMax":max(-f(r,"first_rounding") for r in interp),
        "GemFine":f(gem,"exact"),"GemHit":f(gem,"hit"),"GemBlocked":f(gem,"blocked"),
        "ExampleID":ex16['id'].split('-')[-1],
        "ExA":f"{ex16['A'][0]:.3f}","ExM":f"{ex16['M'][0]:.3f}",
        "ExAc":f"{ex16['Acut']:.3f}","ExMc":f"{ex16['Mcut']:.3f}",
        "ExAMax":f"{max(ex16['A']):.3f}","ExMMax":f"{max(ex16['M']):.3f}",
        "ExSeqA":", ".join(f"{z:.3f}" for z in ex16['A']),
        "ExSeqM":", ".join(f"{z:.3f}" for z in ex16['M']),
        "SharesPB":", ".join(f"{100*f(one(positions,data='pb',model='qwen',control='A_mean',band=k),'share'):.2f}" for k in ('1','2-5','6+')),
        "SharesPRM":", ".join(f"{100*f(one(positions,data='base',model='qwen',control='A_mean',band=k),'share'):.2f}" for k in ('1','2-5','6+')),
        "SmallestTarget": targets[0],
        "LargestTarget": targets[-1],
        "Runs": len(runs) // 2,
        "Seeds": len(design["seeds"]),
        "FirstSeed": min(design["seeds"]),
        "LastSeed": max(design["seeds"]),
        "Test": design["test"],
        "Problems": design["problems"],
        "Dev": design["dev"],
        "Flawed": design["flawed"],
        "Clean": design["clean"],
        "PBFlawed": f"{int(overall[0]['solutions']):,}",
        "PBClean": format(counts["pb_clean"], ","),
        "Train": format(counts["train"], ","),
        "TrainBad": format(counts["flawed"], ","),
        "TrainGood": counts["clean"],
        "Updates": counts["steps"],
        "Rank": counts["rank"],
        "Context": format(counts["length"], ","),
        "GradientLow": min(grad),
        "GradientHigh": max(grad),
        "PairsPB": format(int(one(support, data="pb", source="all")["pairs"]), ","),
        "PairsPRM": format(int(one(support, data="base", source="all")["pairs"]), ","),
        "Dropout": "0.05",
        "ThresholdTrain": 65,
        "ThresholdHold": 85,
        "Fine": "0.025",
        "Quadrature": 48,
        "Cut": "0.05",
        "Warm": "0.5",
        "Temp": design["temperature"],
        "Refits": "2,000",
        "ResetGap": f(stat("base","qwen","E0_reset"),"estimate"),
        "NoAlarm": f(one(rows("reset"),data="base",model="qwen"),"A_mean_zero_pct"),
        "AdjustedMin": min(-f(stat(d,m,"E0_matched_vs_own"),"estimate") for d,m in cells),
        "AdjustedMax": max(-f(stat(d,m,"E0_matched_vs_own"),"estimate") for d,m in cells),
        "ToyGradient": 3/(1+math.exp(-.5-.15*math.log(sum(math.exp(z/.15) for z in [-.7,.3,-.45]))))/sum(1/(1+math.exp(-.5-z)) for z in [-.7,.3,-.45]),
        "Bootstrap": "10,000",
        "Folds": 5,
        "Repeats": 20,
        "Cap": 400,
        "Quant": 85,
        "BandLo": 80,
        "BandHi": 90,
        "Comparisons": len(contrasts),
        "Positive": sum(f(r, "E") > 0 for r in contrasts),
        "Negative": sum(f(r, "hazard_len") < 0 for r in contrasts),
        "StartMin": min(first),
        "StartMax": max(first),
        "EndMin": min(post),
        "EndMax": max(post),
        "MaxK": mx(["K"]),
        "MaxAlarm": mx(["alarm0", "alarm1", "alarm2"]),
        "StepChange": f(ref("pb", "qwen", "change", "first"), "delta"),
        "ExactPre": first[0],
        "ExactPost": post[0],
        "ToyAUC": toy["auc"] * 100,
        "Tipping": ex["break_even_error1_prior"] * 100,
        "ShiftOne": ex["E1"],
        "ShiftLoss": -ex["E2"],
        "ToyPlus": ex["E"],
        "ToyMinus": ex["E_at_5pct_first"],
        "ToyMean": toy["results"]["mean"]["gap"],
        "ToyPeak": toy["results"]["A"]["gap"],
        "TrainPrior": 30,
        "TestPrior": 5,
        "BWeight": f"{design['lambda']:.4f}",
        "Alpha": "0.01",
        "Window": 10,
        "PBMin": min(f(ref("pb", m, "midpoint"), "delta") for m in families),
        "PBMax": max(f(ref("pb", m, "midpoint"), "delta") for m in families),
    }
    write(
        "values",
        [
            r"\newcommand{\res"
            + k
            + "}{"
            + (f"{x:.2f}" if isinstance(x, float) else str(x))
            + "}"
            for k, x in v.items()
        ],
    )


# All panels use page coordinates in bp, measured downwards from the top.
ink = "#261E32"
muted = "#5A5563"
plum = "#6936A1"
orchid = "#855BC0"
green = "#006C64"
pink = "#B31D55"
rose = "#E14673"
rule = "#D7D3DC"
white = "#FFFFFF"


def fonts():
    for tag, mac, linux in [
        ("Reg", "Arial", "Sans-Regular"),
        ("Bold", "Arial Bold", "Sans-Bold"),
        ("Math", "Georgia Italic", "Serif-Italic"),
    ]:
        choices = [
            f"/System/Library/Fonts/Supplemental/{mac}.ttf",
            f"/usr/share/fonts/truetype/liberation2/Liberation{linux}.ttf",
        ]
        pdfmetrics.registerFont(
            TTFont(tag, next(x for x in choices if Path(x).is_file()))
        )


def tint(hexcolor, k):
    assert 0 <= k <= 1
    return "#" + "".join(
        f"{round(255 * (1 - k) + int(hexcolor[j : j + 2], 16) * k):02x}"
        for j in (1, 3, 5)
    )


def signed(x, n=1):
    return f"{x:+.{n}f}".replace("-", "−")


class Plot:
    def __init__(self, n, w, h):
        self.c = Canvas(
            str(F / (n + ".pdf")), pagesize=(w, h), invariant=1, initialFontName="Reg"
        )
        self.c.setTitle(n)
        self.c.setAuthor("Anonymous")
        self.w, self.h = w, h

    def text(self, x, y, s, sz=9, color=ink, a="l", font="Reg"):
        c = self.c
        c.setFont(font, sz)
        width = pdfmetrics.stringWidth(s, font, sz)
        left = x - width * {"l": 0, "c": 0.5, "r": 1}[a]
        assert left >= -0.1 and left + width <= self.w + 0.1, (s, left, width, self.w)
        c.setFillColor(HexColor(color))
        {"l": c.drawString, "r": c.drawRightString, "c": c.drawCentredString}[a](
            x, self.h - y, s
        )

    def line(self, x, y, a, b, color=ink, w=0.65, dash=()):
        c = self.c
        c.setLineWidth(w)
        c.setStrokeColor(HexColor(color))
        c.setDash(dash)
        c.line(x, self.h - y, a, self.h - b)
        c.setDash([])

    def rect(self, x, y, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, self.h - y - h, w, h, stroke=0, fill=1)

    def circle(self, x, y, r, color, outline=None, w=0.75):
        c = self.c
        c.setLineWidth(w)
        c.setFillColor(HexColor(color))
        if outline:
            c.setStrokeColor(HexColor(outline))
        c.circle(x, self.h - y, r, stroke=int(outline is not None), fill=1)

    def polygon(self, vertices, color):
        p = self.c.beginPath()
        for i, (x, y) in enumerate(vertices):
            (p.moveTo if not i else p.lineTo)(x, self.h - y)
        p.close()
        self.c.setFillColor(HexColor(color))
        self.c.drawPath(p, stroke=0, fill=1)

    def arrow(self, x, y, a, b, color=ink, w=0.9, r=3.6):
        length = math.hypot(b - y, a - x)
        u, v = (a - x) / length, (b - y) / length
        xe, ye = a - u * r, b - v * r
        self.line(x, y, xe, ye, color, w)
        self.polygon(
            [
                (a, b),
                (xe - v * r * 0.57, ye + u * r * 0.57),
                (xe + v * r * 0.57, ye - u * r * 0.57),
            ],
            color,
        )

    def ribbon(self, x, y, x2, y2, width, col):
        """A horizontal cut across each ribbon always has the same width."""
        c = self.c
        d = width / 2
        a, b = self.h - y, self.h - y2
        m = a + 0.50 * (b - a)
        path = c.beginPath()
        path.moveTo(x - d, a)
        path.curveTo(x - d, m, x2 - d, m, x2 - d, b)
        path.lineTo(x2 + d, b)
        path.curveTo(x2 + d, m, x + d, m, x + d, a)
        path.close()
        c.setFillColor(HexColor(col))
        c.drawPath(path, stroke=0, fill=1)

    def save(self):
        self.c.save()


def example():
    p = Plot("example", 218, 176)
    scores = [-0.7, 0.3, -0.45]
    steps = [33, 109, 185]
    h = read("design")["margin"] / 2
    tau = read("design")["temperature"]
    weights = [
        [1 / (1 + math.exp(-h - z)) for z in scores],
        [math.exp((z - max(scores)) / tau) for z in scores],
    ]
    total_mean=sum(weights[0])/len(scores)
    total_max=1/(1+math.exp(-h-max(scores)-tau*math.log(sum(weights[1]))))
    for j, vals in enumerate(weights):
        share = [v / sum(vals) for v in vals]
        assert abs(sum(share) - 1) < 1e-12
        p.text(
            109,
            10 if not j else 173,
            ["Logit gradients with mean pooling", "Logit gradients with smooth max"][j],
            10,
            ink,
            "c",
            "Bold",
        )
        size = 49 if not j else 49*total_max/total_mean
        source = 109 - size / 2
        for i, x in enumerate(steps):
            w = size * share[i]
            col = rose if i == 1 else orchid
            y1, y2 = (16, 49) if not j else (158, 125)
            # Fine dashed guides trace the two smallest contributions in print.
            if w < 0.5:
                path = p.c.beginPath()
                path.moveTo(source + w / 2, p.h - y1)
                path.curveTo(
                    source + w / 2,
                    p.h - (y1 + y2) / 2,
                    x,
                    p.h - (y1 + y2) / 2,
                    x,
                    p.h - y2,
                )
                p.c.setDash([1.6, 1.8])
                p.c.setLineWidth(0.55)
                p.c.setStrokeColor(HexColor(plum))
                p.c.drawPath(path, stroke=1, fill=0)
                p.c.setDash([])
            p.ribbon(source + w / 2, y1, x, y2, w, col)
            source += w
            p.text(
                x,
                59 if not j else 121,
                f"{share[i] * 100:.1f}%",
                10,
                pink if i == 1 else plum,
                "c",
                "Bold",
            )
        p.rect(109 - size / 2, 14 if not j else 158, size, 2, ink)
    p.rect(0, 65, 218, 45, "#F6F4F9")
    p.rect(76, 65, 66, 45, "#FCE4EC")
    for i, (x, eq) in enumerate(zip(steps, ["2x + 3 = 11", "2x = 8", "x = 4"])):
        p.text(x, 80, eq, 11.6, ink, "c", "Math")
        p.text(
            x,
            94,
            "z = " + signed(scores[i], 2),
            9.4,
            pink if i == 1 else muted,
            "c",
            "Bold" if i == 1 else "Reg",
        )
        p.text(
            x,
            105,
            ["Pass", "False alarm", "Not reached"][i],
            8.6,
            pink if i == 1 else muted,
            "c",
            "Bold" if i == 1 else "Reg",
        )
    p.arrow(64, 76, 78, 76, ink, 0.8, 3.8)
    p.arrow(140, 76, 154, 76, ink, 0.8, 3.8)
    p.save()


def overview():
    # The same six columns run through the calibration and localization panels.
    p = Plot("position", 454, 226)
    centers = [100 + 63 * i + 6 * (i // 3) for i in range(6)]
    for j, d in enumerate(sources):
        x = centers[3 * j + 1]
        p.text(x, 10, sources[d], 10.4, ink, "c", "Bold")
        p.line(x - 93, 15, x + 93, 15, ink, 0.85)
    for x, (_, m) in zip(centers, cells):
        p.text(x, 26, families[m], 8.6, ink, "c", "Bold")
    p.text(0, 41, "(a)  First false alarms on clean solutions", 9.6, ink, "l", "Bold")
    p.text(452, 41, "Smooth max − mean  (pp)", 8.6, muted, "r")
    for i, label in enumerate(["Step 1", "Steps 2–5", "Steps 6+"]):
        y = 45 + 16 * i
        p.text(0, y + 10.5, label, 8.7, ink, "l", "Bold" if i == 0 else "Reg")
        for x, (d, m) in zip(centers, cells):
            v = f(match(d, m), "alarm" + str(i))
            col = "#C06313" if v > 0 else "#236993"
            bounds=stat(d,m,"global_alarm"+str(i)+"_AM")
            if f(bounds,"lo")<=0<=f(bounds,"hi"):
                col="#A2A1A4"
            k = .18
            p.rect(x - 30.5, y, 61, 15, tint(col, k))
            p.text(
                x, y + 10.65, signed(v, 2), 9, white if k >= 0.69 else ink, "c", "Bold"
            )
    p.text(
        0, 108, "(b)  Exact localization of first-step errors", 9.6, ink, "l", "Bold"
    )
    p.circle(257, 105, 2.5, plum)
    p.text(264, 108, "One cutoff", 8.7)
    p.arrow(310, 105, 325, 105, muted, 0.85, 3.4)
    p.rect(330, 102.5, 5, 5, ink)
    p.text(340, 108, "Matched by position", 8.7)
    # Each error bar is a marginal pointwise range. Do not interpolate limits.
    yscale = lambda v: 161 - 1.77 * v
    for y in [-15, 0, 15, 25]:
        p.text(
            58,
            yscale(y) + 3,
            str(y).replace("-", "−"),
            8.5,
            ink if y == 0 else muted,
            "r",
        )
        for left, right in [(69, 257), (264, 452)]:
            p.line(
                left,
                yscale(y),
                right,
                yscale(y),
                muted if y == 0 else rule,
                0.7 if y == 0 else 0.4,
                () if y == 0 else (1.5, 1.6),
            )
    p.text(0, 149, "Δ Exact", 8.6, ink, "l", "Bold")
    p.text(0, 160, "(pp)", 8.4, muted)
    for i, (x, (d, m)) in enumerate(zip(centers, cells)):
        a, b = ref(d, m, "global", "first"), ref(d, m, "midpoint", "first")
        x0, x1 = x - 15, x + 15
        p.line(x0, yscale(f(a, "delta")), x1, yscale(f(b, "delta")), plum, 1.4)
        for j, (u, r) in enumerate(((x0, a), (x1, b))):
            color = ink if j else plum
            lo, hi, mid = [yscale(f(r, key)) for key in ["low", "high", "delta"]]
            p.line(u, lo, u, hi, color, 0.9)
            for h in [lo, hi]:
                p.line(u - 2.25, h, u + 2.25, h, color, 0.9)
            if j == 0:
                p.circle(u, mid, 3, plum, white, 0.6)
            else:
                p.rect(u - 2.85, mid - 2.85, 5.7, 5.7, ink)
        p.text(x - 16, 204, signed(f(a, "delta")), 8.8, plum, "c", "Bold")
        p.arrow(x - 2.8, 201, x + 3.4, 201, muted, 0.7, 2.5)
        p.text(x + 17, 204, signed(f(b, "delta")), 8.8, ink, "c", "Bold")
        a=stat(d,m,"change")
        p.text(x,220,"["+signed(f(a,"lo"))+", "+signed(f(a,"hi"))+"]",8.0,ink,"c")
    p.text(0, 204, "Before / after", 8.6, ink, "l", "Bold")
    p.text(0, 220, "Change, 95%", 8.4, ink, "l", "Bold")
    p.save()


def simulation():
    p=Plot("mixture",218,126)
    a=toy["results"]["A"]["delta_pp"]
    t=100*a["break_even_error1_prior"]
    X=lambda q: 21+1.84*q
    Y=lambda e: 90-3.2*e
    p.text(0,9,"Δ Exact (pp) in the two-step model",9,ink,"l","Bold")
    for j in (0,10,20):
        p.line(X(0),Y(j),X(100),Y(j),muted if not j else rule,.6)
        p.text(16,Y(j)+3,str(j),8,muted,"r")
    p.line(X(0),Y(a["E2"]),X(t),Y(0),green,1.6)
    p.line(X(t),Y(0),X(100),Y(a["E1"]),plum,1.6)
    p.circle(X(t),Y(0),2.3,ink)
    p.line(X(t),Y(0)-3,X(t),61,muted,.6,(2,2))
    p.text(X(t),56,f"Tie at {t:.2f}%",8.2,ink,"c")
    p.text(204,16,signed(a["E1"],2),8.4,plum,"r")
    p.text(22,103,signed(a["E2"],2),8.2,green,"l")
    for j in (0,25,50,75,100):
        p.text(X(j),113,str(j),8,muted,"c")
    p.text(112,124,"Share of test errors at step 1 (%)",8.7,ink,"c")
    p.save()

def curves():
    p=Plot("operating",454,197)
    p.text(0,9,"Δ Exact (pp)",9.6,ink,"l","Bold")
    p.line(101,6,119,6,plum,1.25)
    p.text(124,9,"Smooth max − mean",8.7)
    p.rect(225,2,16,7,"#DAD4EE")
    p.text(246,9,"Pointwise 95% range",8.7)
    p.circle(362,6,2.2,white,ink,.9)
    p.text(369,9,"Q85 (post hoc)",8.7)
    grid={(r["data"],r["family"],r["arm"],int(r["percentile"])):f(r,"Exact") for r in rows("grid")}
    limit=max(abs(f(stat(d,m,"q"+str(q)),key)) for d,m in cells for q in range(1,101) for key in ("lo","hi","estimate"))
    lim=max(15,math.ceil(limit/5)*5)
    for i,d in enumerate(sources):
        X=lambda q:71+201*i+1.74*q
        p.text(X(50),24,sources[d],10,ink,"c","Bold")
        for j,m in enumerate(families):
            h=50+48*j
            Y=lambda v:h-21*v/lim
            if not i:p.text(0,h+3,families[m],8.6,ink,"l","Bold")
            data=[stat(d,m,"q"+str(q)) for q in range(1,101)]
            def pts(k):return [(X(q),Y(f(a,k))) for q,a in enumerate(data,1)]
            p.polygon(pts("lo")+pts("hi")[::-1],"#DAD4EE")
            for l in (-10,0,10):
                p.line(X(0),Y(l),X(100),Y(l),muted if not l else rule,.55,() if not l else (2,2))
                p.text(X(0)-4,Y(l)+2.7,str(l).replace("-","−"),8,muted,"r")
            xy=pts("estimate")
            for q,a in enumerate(data,1):
                assert abs(grid[d,m,"A",q]-grid[d,m,"A_mean",q]-f(a,"estimate"))<1e-7
            for a,b in zip(xy,xy[1:]):p.line(*a,*b,plum,1.05)
            p.circle(*xy[84],2.1,white,ink,.85)
        for q in (0,20,40,60,80,100):p.text(X(q),181,str(q),8.5,muted,"c")
        p.text(X(50),195,"Clean calibration percentile",9,ink,"c","Bold")
    p.save()


def render():
    for dr in (F, T):
        dr.mkdir(exist_ok=True, parents=True)
    fonts()
    tables()
    extra_tables()
    example()
    overview()
    curves()
    simulation()


if __name__ == "__main__":
    render()
