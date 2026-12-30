"""Replay the frozen 31 runs in isolation, including the paired bootstrap."""
import csv, json, shutil, subprocess, sys, tempfile
from pathlib import Path
from src.metrics_p1 import SolutionTrace, fit_sol_f1_threshold, evaluate_p1_decomposition

archive = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as tmp:
    base = Path(tmp)
    dst = base / "outputs"
    dst.mkdir()
    work = shutil.copytree("src/risk", base / "risk")
    with (work / "dev.csv").open("w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["run","auc","solf1","dispersion"])
        for p in sorted(Path("data").glob("wave*/metrics.json")):
            name = p.parent.name
            (dst / name).symlink_to(archive / name)
            assert json.loads(p.read_text())["datasets"] == json.loads((dst/name/p.name).read_text())["datasets"]
            traces = [SolutionTrace(**{k:r[k] for k in ("solution_id","problem_id","step_scores","first_error_step")})
                      for r in map(json.loads,(dst/name/"preds_processbench_full_dev.jsonl").read_text().splitlines())]
            m = evaluate_p1_decomposition(traces, fit_sol_f1_threshold(traces)).to_dict()
            w.writerow([name,m["step_auroc"],m["sol_f1"],m["t2_over_feas"]])
    subprocess.run([sys.executable, str(work/"compare.py")],check=True)
    for name in ("dev","bootstrap","risk"):
        text = (work/(name+".csv")).read_text()
        target = Path("data/risk",name+".csv")
        if "--export" in sys.argv:
            target.write_text(text)
        assert target.read_text()==text,name
