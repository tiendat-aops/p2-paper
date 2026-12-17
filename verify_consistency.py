"""Fail on stale artifacts, unbound results, broken identities and changed comparisons."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

if not __debug__:
    sys.exit("Run without -O")
root = Path(__file__).resolve().parent
assert Path.cwd() == root
for line in Path("snapshot.sha256").read_text().splitlines():
    digest, name = line.split(maxsplit=1)
    assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
with TemporaryDirectory() as d:
    tmp = Path(d)
    for dr in ["data", "src"]:
        (tmp / dr).symlink_to(root / dr)
    for dr in ["tables", "figures"]:
        (tmp / dr).mkdir()
    subprocess.run([sys.executable, str(root / "generate.py")], cwd=d, check=True)
    for pattern in ["tables/*.tex", "figures/*.pdf"]:
        files = {p.relative_to(tmp) for p in tmp.glob(pattern)}
        assert files == set(Path().glob(pattern)), pattern
        for f in files:
            assert f.read_bytes() == (tmp / f).read_bytes(), f
values = dict(
    re.findall(
        r"\\newcommand\{\\res(\w+)\}\{([^}]+)\}", Path("tables/values.tex").read_text()
    )
)
paper = "\n".join(Path(f + ".tex").read_text() for f in ("main", "appendix", "opening"))
for name in re.findall(r"\\res([A-Z]\w*)", paper):
    assert name in values, name
for line in paper.splitlines():
    clean = re.sub(
        r"Qwen[23]\.5|PRM800K|A100|11pt|Table~14|95\\%|100\\%|100\\,|0\.94\\textwidth|[0-9]pt",
        "",
        line,
    )
    assert not re.search(r"\d+\.\d+|(?<![\w])\d{2,}|\d+\\%", clean), line
assert set(re.findall(r"\\cite[pt](?:\[[^]]+\])?\{([^}]+)\}", paper)) <= set(
    re.findall(r"@\w+\{([^,]+)", Path("references.bib").read_text())
)
# Independent means and direction checks on the archived metrics.
records = [
    json.loads(p.read_text()) for p in Path("data").glob("wave[ABC]_*/metrics.json")
]
assert len(records) == int(values["Count"])
pb = "processbench_full"


def get(loss, field, ds=pb, model="Qwen/Qwen3.5-4B", seed=None, n=2000):
    a = [
        r["datasets"][ds][field]
        for r in records
        if r["model"] == model
        and r["train_size"] == n
        and r["loss_type"].startswith(f"L{loss}_")
        and (seed is None or seed == r["seed"])
    ]
    assert len(a) == (
        3
        if model.endswith("3.5-4B")
        and n == 2000
        and loss in [1, 3, 4, 6]
        and seed is None
        else 1
    )
    return mean(a)


for i, w in enumerate("One Two Three Four Five Six".split(), 1):
    for suf, key in zip(
        "F Ex Cl I D R T A H K".split(),
        "sol_f1 exact_err_acc clean_acc t1_misordering t2_dispersion t2_over_feas t3_total step_auroc t3_clean_tradeoff t3_calibration_shift".split(),
    ):
        assert f"{get(i, key):.1f}" == values[w + suf]
    assert values[w + "Gap"] == f"{get(6, 'sol_f1') - get(i, 'sol_f1'):.1f}"
for ds in [pb, "prm800k"]:
    assert get(3, "step_auroc", ds) > get(6, "step_auroc", ds)
    assert get(3, "sol_f1", ds) < get(6, "sol_f1", ds)
for model in {r["model"] for r in records}:

    def at(l, k):
        return get(l, k, model=model, seed=42)

    assert at(4, "t1_misordering") < at(1, "t1_misordering")
    assert at(6, "sol_f1") > at(1, "sol_f1")
    assert (at(4, "sol_f1") > at(1, "sol_f1")) == model.endswith("3.5-4B")
    if not model.endswith("3.5-4B"):
        assert at(6, "t2_over_feas") > at(1, "t2_over_feas")
assert float(values["Reduction"]) < float(values["Target"])
print(
    "PASS: snapshot, identities, paper macros, citations, comparisons, tables and vector figures"
)
