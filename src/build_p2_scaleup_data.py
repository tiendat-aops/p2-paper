"""Build strictly problem-disjoint nested PRM800K scaling splits (500 / 2000 / 8000) & Full ProcessBench eval.

Reads:
  - Raw PRM800K phase-2 train (`/home/exouser/tuan/datnt/error_detection/data/raw/phase2_train.jsonl`, 97,782 rows)
  - Existing P1 / Pilot2A dev & test JSONLs (to guarantee ZERO problem leakage across all dev/test benchmarks!)
  - HuggingFace cached `Qwen/ProcessBench` (all 3,400 solutions across gsm8k, math, olympiadbench, omnimath)

Outputs into `--output_dir`:
  - `train_500.jsonl` (400E + 100C, 500 distinct problems)
  - `train_2000.jsonl` (1,600E + 400C, 2,000 distinct problems; strict superset of train_500!)
  - `train_8000.jsonl` (up to 8,000 balanced traces, 80%E / 20%C, strictly problem-disjoint from all eval sets; superset of train_2000!)
  - `full_processbench_test.jsonl` (all ProcessBench solutions whose problem is NOT in `pilot2a_processbench_dev.jsonl`, with `subset` & `final_answer_correct` preserved)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple


def norm_problem_key(problem: str) -> str:
    s = re.sub(r"\s+", " ", (problem or "").strip().lower())
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(rows: Sequence[Dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def parse_prm800k_phase2_row(row: Dict, row_idx: int) -> Optional[Dict]:
    """Extract `(problem, steps, first_error_step)` from a raw PRM800K phase-2 JSONL record."""
    q = row.get("question") or {}
    problem = (q.get("problem") or "").strip()
    label_obj = row.get("label") or {}
    raw_steps = label_obj.get("steps") or []
    if not problem or not raw_steps:
        return None

    steps: List[str] = []
    first_error_1idx = 0
    saw_unlabeled = False

    for s_idx, st in enumerate(raw_steps, start=1):
        comps = st.get("completions") or []
        chosen_idx = st.get("chosen_completion")
        human_comp = st.get("human_completion")

        chosen = None
        if chosen_idx is not None and 0 <= int(chosen_idx) < len(comps):
            chosen = comps[int(chosen_idx)]
        elif human_comp is not None:
            chosen = human_comp
        elif comps:
            # In PRM800K phase-2, when an error occurs, chosen_completion can be None if annotator stopped at a -1 completion
            neg_comps = [c for c in comps if c.get("rating") == -1]
            chosen = neg_comps[0] if neg_comps else comps[0]

        if not chosen:
            saw_unlabeled = True
            break

        text = (chosen.get("text") or "").strip()
        rating = chosen.get("rating")
        if not text:
            saw_unlabeled = True
            break
        steps.append(text)

        if rating == -1 and first_error_1idx == 0:
            first_error_1idx = s_idx
            break  # Keep prefix up to and including first error step!
        elif rating is None and human_comp is None:
            saw_unlabeled = True

    if not steps or len(steps) > 25:
        return None

    finish_reason = (label_obj.get("finish_reason") or "").lower()
    if first_error_1idx == 0:
        # Clean trace MUST finish with a verified solution and have no missing ratings
        if finish_reason != "solution" or saw_unlabeled:
            return None

    pkey = norm_problem_key(problem)
    return {
        "solution_id": f"prm800k_tr_{row_idx}",
        "problem_id": f"prm800k_p_{pkey}",
        "problem_key": pkey,
        "problem": problem,
        "steps": steps,
        "first_error_step": first_error_1idx,
        "slice_name": "prm800k_train",
    }


def build_full_processbench_eval(dev_problem_keys: Set[str], output_path: str) -> Tuple[int, Set[str]]:
    from datasets import load_dataset

    pb = load_dataset("Qwen/ProcessBench")
    rows: List[Dict] = []
    all_pb_keys: Set[str] = set()

    for subset in ("gsm8k", "math", "olympiadbench", "omnimath"):
        if subset not in pb:
            continue
        for idx, item in enumerate(pb[subset]):
            prob = item["problem"].strip()
            pkey = norm_problem_key(prob)
            all_pb_keys.add(pkey)
            if pkey in dev_problem_keys:
                continue
            steps = [str(s).strip() for s in item["steps"] if str(s).strip()]
            raw_lbl = int(item["label"])
            first_err = (raw_lbl + 1) if raw_lbl >= 0 else 0
            final_ok = bool(item.get("final_answer_correct", first_err == 0))
            rows.append({
                "solution_id": f"pb_full_{subset}_{item.get('id', idx)}",
                "problem_id": f"pb_p_{pkey}",
                "problem_key": pkey,
                "subset": subset,
                "generator": item.get("generator", "unknown"),
                "problem": prob,
                "steps": steps,
                "first_error_step": first_err,
                "final_answer_correct": final_ok,
                "slice_name": f"pb_{subset}",
            })

    save_jsonl(rows, output_path)
    return len(rows), all_pb_keys


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw_phase2_train", type=str, required=True)
    parser.add_argument("--eval_dir", type=str, required=True, help="Dir containing pilot2a_* and pilot1_* JSONLs.")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    rng = random.Random(args.seed)

    # 1. Collect ALL forbidden problem keys from every dev/test eval file
    forbidden_keys: Set[str] = set()
    pb_dev_keys: Set[str] = set()
    for fname in os.listdir(args.eval_dir):
        if not fname.endswith(".jsonl") or fname.startswith("prm800k_train"):
            continue
        for r in load_jsonl(os.path.join(args.eval_dir, fname)):
            pk = norm_problem_key(r["problem"])
            forbidden_keys.add(pk)
            if "processbench_dev" in fname:
                pb_dev_keys.add(pk)

    # 2. Build Full ProcessBench test split (strictly disjoint from processbench_dev)
    full_pb_path = os.path.join(args.output_dir, "full_processbench_test.jsonl")
    n_pb, pb_keys = build_full_processbench_eval(pb_dev_keys, full_pb_path)
    forbidden_keys.update(pb_keys)
    print(f"[Data] Built full ProcessBench test ({n_pb} solutions) -> {full_pb_path}")
    print(f"[Data] Total excluded eval problem keys: {len(forbidden_keys)}")

    # 3. Parse raw PRM800K phase-2 train (strictly disjoint from all eval problems)
    err_by_prob: Dict[str, List[Dict]] = {}
    clean_by_prob: Dict[str, List[Dict]] = {}
    with open(args.raw_phase2_train, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            parsed = parse_prm800k_phase2_row(json.loads(line), idx)
            if parsed is None or parsed["problem_key"] in forbidden_keys:
                continue
            if parsed["first_error_step"] > 0:
                err_by_prob.setdefault(parsed["problem_key"], []).append(parsed)
            else:
                clean_by_prob.setdefault(parsed["problem_key"], []).append(parsed)

    print(
        f"[Data] Clean disjoint PRM800K train pool: {len(err_by_prob)} unique err problems "
        f"({sum(len(v) for v in err_by_prob.values())} traces), "
        f"{len(clean_by_prob)} unique clean problems ({sum(len(v) for v in clean_by_prob.values())} traces)"
    )

    # Assign 1 trace per unique problem first for clean 500 & 2000 nested splits (80% err / 20% clean),
    # then allow up to 3 diverse traces per problem for 8000 split if unique problems < 8000!
    err_pids = sorted(err_by_prob.keys())
    clean_pids = sorted(clean_by_prob.keys())
    rng.shuffle(err_pids)
    rng.shuffle(clean_pids)

    # Disjoint problem assignment for 1-per-problem pool
    used_for_clean: Set[str] = set()
    one_per_clean: List[Dict] = []
    for pk in clean_pids:
        one_per_clean.append(rng.choice(clean_by_prob[pk]))
        used_for_clean.add(pk)
        if len(one_per_clean) >= 1600:
            break

    one_per_err: List[Dict] = []
    for pk in err_pids:
        if pk in used_for_clean:
            continue
        one_per_err.append(rng.choice(err_by_prob[pk]))

    # Build nested 500 (400E+100C) and 2000 (1600E+400C)
    split_500 = one_per_err[:400] + one_per_clean[:100]
    rng.shuffle(split_500)
    save_jsonl(split_500, os.path.join(args.output_dir, "train_500.jsonl"))

    split_2000 = one_per_err[:1600] + one_per_clean[:400]
    rng.shuffle(split_2000)
    save_jsonl(split_2000, os.path.join(args.output_dir, "train_2000.jsonl"))

    # Build 8000 (6400E + 1600C): strict superset of 2000, sampling additional diverse traces per problem if needed
    extra_err: List[Dict] = list(one_per_err)
    seen_ids = {r["solution_id"] for r in extra_err}
    if len(extra_err) < 6400:
        for pk in err_pids:
            for cand in err_by_prob[pk]:
                if cand["solution_id"] not in seen_ids:
                    extra_err.append(cand)
                    seen_ids.add(cand["solution_id"])
                    if len(extra_err) >= 6400:
                        break
            if len(extra_err) >= 6400:
                break

    extra_clean: List[Dict] = list(one_per_clean)
    seen_cids = {r["solution_id"] for r in extra_clean}
    if len(extra_clean) < 1600:
        for pk in clean_pids:
            for cand in clean_by_prob[pk]:
                if cand["solution_id"] not in seen_cids:
                    extra_clean.append(cand)
                    seen_cids.add(cand["solution_id"])
                    if len(extra_clean) >= 1600:
                        break
            if len(extra_clean) >= 1600:
                break

    split_8000 = extra_err[:6400] + extra_clean[:1600]
    rng.shuffle(split_8000)
    save_jsonl(split_8000, os.path.join(args.output_dir, "train_8000.jsonl"))

    print(
        f"[Data] Saved nested splits: train_500 ({len(split_500)}), "
        f"train_2000 ({len(split_2000)}), train_8000 ({len(split_8000)})"
    )


if __name__ == "__main__":
    main()
