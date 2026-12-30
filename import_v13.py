"""Copy only aggregate evidence and derive dataset sizes without exporting prompts."""

import json, shutil, sys
from pathlib import Path

s = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("../paper-brainstorm")
d = Path("data/v13")
d.mkdir(parents=True, exist_ok=True)
for folder, names in {
    "multiplicity": "runs overall position matched refit gradient sensitivity",
    "survey": "grid contrasts bands support",
    "v13": "mixture",
}.items():
    for name in names.split():
        shutil.copyfile(
            s / "p2/analysis" / folder / (name + ".csv"), d / (name + ".csv")
        )
for source, name in [
    ("p2/analysis/v13/review_checks.json", "review_checks.json"),
    ("results_p2_e5/contrasts.json", "e5.json"),
    ("results_p2_e5/all_scores.csv", "e5_scores.csv"),
    ("results_p2_e5/lock/frozen.json", "design.json"),
    ("results_p2_amean/effects.csv", "effects4.csv"),
    ("results_p2_scale9/effects.csv", "effects9.csv"),
]:
    shutil.copyfile(s / source, d / name)
labels = json.loads((s / "results_p2_e6x/lock/labels.json").read_text())
train = [
    json.loads(line)["first_error_step"]
    for line in (s / "results_p2_e3/source/data/train_2000.jsonl").open()
]
cfg = json.loads(
    (s / "results_p2_e5/qwen/outputs/e5_qwen_A_s7001/config.json").read_text()
)
meta = dict(
    pb_clean=sum(k.startswith("pb/") and v["e"] == 0 for k, v in labels.items()),
    train=len(train),
    flawed=sum(e > 0 for e in train),
    clean=train.count(0),
    steps=cfg["epochs"] * len(train) // cfg["batch_solutions"],
    rank=cfg["lora_r"],
    length=cfg["max_length"],
)
(d / "counts.json").write_text(json.dumps(meta, indent=2) + "\n")
