"""Recompute full PB alarm rates and Exact from the archived follow-up."""
import csv, json, math, sys
from pathlib import Path
from statistics import mean
from src.metrics_p1 import SolutionTrace, evaluate_p1_decomposition, fit_sol_f1_threshold

base=Path(sys.argv[1])
ds="processbench_full"
results=[]
for p in sorted((base/"outputs").glob("waveR*/metrics.json")):
    m=json.loads(p.read_text())
    assert m["train_size"]==2000 and m["batch_solutions"]==8 and m["model"]=="Qwen/Qwen3.5-4B"
    def read(part):
        return list(map(json.loads,(p.parent/f"preds_{ds}_{part}.jsonl").read_text().splitlines()))
    dev,test=read("dev"),read("test")
    assert not {r["problem_id"] for r in dev}&{r["problem_id"] for r in test}
    def traces(rows):
        return [SolutionTrace(**{k:r[k] for k in ("solution_id","problem_id","first_error_step","step_scores")}) for r in rows]
    f=evaluate_p1_decomposition(traces(test),fit_sol_f1_threshold(traces(dev))).to_dict()["sol_f1"]
    assert abs(f-m["datasets"][ds]["sol_f1"])<1e-7
    def prefix(r):
        e=r["first_error_step"]
        return max(r["step_scores"][:e-1] if e else r["step_scores"],default=-math.inf)
    def q(err,budget):
        groups={}
        for r in dev:
            if bool(r["first_error_step"])==err:
                key=r["problem_id"]
                groups[key]=max(groups.get(key,-math.inf),prefix(r))
        return (sorted(groups.values())+[math.inf])[math.ceil((len(groups)+1)*(100-budget)/100)-1]
    t=max(q(False,10),q(True,5))
    c=[r for r in test if not r["first_error_step"]]
    e=[r for r in test if r["first_error_step"]]
    row=dict(run=p.parent.name,loss=m["loss_type"],seed=m["seed"],alpha=10,beta=5,solf1=f,
             fpr=100*mean(prefix(r)>t for r in c),early=100*mean(prefix(r)>t for r in e),
             exact=100*mean(prefix(r)<=t<r["step_scores"][r["first_error_step"]-1] for r in e))
    ref,=[r for r in csv.DictReader((base/"risk.csv").open()) if r["run"]==row["run"] and r["ds"]==ds
          and (r["alpha"],r["beta"],r["grouped"])==("10","5","True")]
    for k in ("solf1","early","exact","fpr"):
        assert abs(row[k]-float(ref[k]))<1e-7
    results.append(row)
assert len(results)==21
out=Path("data/risk/followup.csv")
if "--export" in sys.argv:
    with out.open("w") as fp:
        w=csv.DictWriter(fp,results[0],lineterminator="\n")
        w.writeheader()
        w.writerows(results)
assert list(csv.DictReader(out.open()))==[{k:str(v) for k,v in r.items()} for r in results]
print("PASS",len(results),"follow-up runs")
