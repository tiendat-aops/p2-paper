"""Fast Batched A100 Trainer & Full OOD Evaluator for P2 Wave A (6-Loss), Wave B (Scaling), and Wave C (Backbones).

Key upgrades over Pilot 2A:
  - Supports all 6 controlled objectives (`L1_bce`, `L2_weighted_bce`, `L3_pooled_step_auc`,
    `L4_within_margin`, `L5_cross_err_only`, `L6_cross_margin`).
  - Batched BF16 forward pass with gradient checkpointing (`batch_solutions=8` fits comfortably on A100-40GB
    and runs ~4-6x faster than single-example loop!).
  - Evaluates simultaneously on PRM800K held-out (500), ProcessBench held-out (500), Full ProcessBench (~3,200,
    with per-subset GSM8K/MATH/OlympiadBench/Omni-MATH & Right-Answer/Wrong-Process breakdown!), and Pilot 1 cohort (400).
  - Saves per-solution predicted step logits for downstream Wave E routing & mechanistic analysis.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from metrics_p1 import (
    SolutionTrace,
    evaluate_p1_decomposition,
    fit_sol_f1_threshold,
    predict_first_error_step,
    problem_cluster_bootstrap_ci,
)
from losses_6way import ALL_LOSS_TYPES, compute_verifier_loss

STEP_SEP_TOKEN = "<|step_sep|>"


def format_single_pass_solution(problem: str, steps: Sequence[str]) -> str:
    body = "".join(f"\nStep {idx}: {st}{STEP_SEP_TOKEN}" for idx, st in enumerate(steps, start=1))
    return f"Problem: {problem}\nSolution:{body}"


def load_jsonl(path: str) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(rows: Sequence[Dict], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name_or_path", type=str, required=True)
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument(
        "--eval_spec",
        nargs=3,
        metavar=("NAME", "DEV_JSONL", "TEST_JSONL"),
        action="append",
        required=True,
    )
    parser.add_argument("--loss_type", type=str, choices=list(ALL_LOSS_TYPES), required=True)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--distill_weight", type=float, default=0.3)
    parser.add_argument("--batch_solutions", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--skip_if_done", action="store_true", default=False)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    out_json = os.path.join(args.output_dir, "metrics.json")
    if args.skip_if_done and os.path.exists(out_json):
        print(f"[Skip] Already completed: {out_json}")
        return

    t0 = time.time()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, trust_remote_code=True)
    tokenizer.add_special_tokens({"additional_special_tokens": [STEP_SEP_TOKEN]})
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    sep_token_id = tokenizer.convert_tokens_to_ids(STEP_SEP_TOKEN)

    backbone = AutoModel.from_pretrained(
        args.model_name_or_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        trust_remote_code=True,
    )
    backbone.resize_token_embeddings(len(tokenizer))
    if hasattr(backbone, "gradient_checkpointing_enable"):
        backbone.gradient_checkpointing_enable()
    if hasattr(backbone.config, "use_cache"):
        backbone.config.use_cache = False

    # Discover linear projection module names robustly across Qwen2.5, Qwen3.5, Gemma 3/4, Llama
    target_candidates = {"q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj", "gate_proj"}
    present_modules = {
        name.split(".")[-1]
        for name, mod in backbone.named_modules()
        if isinstance(mod, nn.Linear) and name.split(".")[-1] in target_candidates
    }
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=2 * args.lora_r,
        lora_dropout=0.05,
        target_modules=sorted(present_modules) if present_modules else ["q_proj", "v_proj"],
        modules_to_save=["embed_tokens"],
    )
    backbone = get_peft_model(backbone, lora_cfg)
    hidden_size = getattr(backbone.config, "hidden_size", None)
    if hidden_size is None and hasattr(backbone.config, "text_config"):
        hidden_size = backbone.config.text_config.hidden_size
    first_device = next(backbone.parameters()).device
    step_head = nn.Linear(int(hidden_size), 1, dtype=torch.float32).to(first_device)

    trainable_params = [p for p in backbone.parameters() if p.requires_grad] + list(step_head.parameters())
    train_rows = load_jsonl(args.train_jsonl)
    total_steps = max(1, math.ceil(len(train_rows) / args.batch_solutions) * args.epochs)

    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=args.lr * 0.1)

    def forward_batch_scores(batch_recs: Sequence[Dict], grad: bool) -> List[torch.Tensor]:
        texts = [format_single_pass_solution(r["problem"], r["steps"]) for r in batch_recs]
        enc = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(first_device)
        attn_mask = enc["attention_mask"].to(first_device)

        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = backbone(input_ids=input_ids, attention_mask=attn_mask)
            h_last = out.last_hidden_state  # [B, L, D]
            batch_logits: List[torch.Tensor] = []
            for b_idx in range(len(batch_recs)):
                sep_pos = (input_ids[b_idx] == sep_token_id).nonzero(as_tuple=False).squeeze(-1)
                if sep_pos.numel() == 0:
                    last_valid = int(attn_mask[b_idx].sum().item()) - 1
                    sep_pos = torch.tensor([max(0, last_valid)], device=first_device)
                step_h = h_last[b_idx, sep_pos].float()
                batch_logits.append(step_head(step_h).squeeze(-1))
        return batch_logits

    dest = Path(args.output_dir)
    (dest/"config.json").write_text(json.dumps(vars(args),indent=2))
    if args.smoke:
        def length(r):
            text=format_single_pass_solution(r["problem"],r["steps"])
            return len(tokenizer(text, verbose=False)["input_ids"])
        train_rows=sorted(train_rows,key=length,reverse=True)[:args.batch_solutions]
        print("Longest batch lengths",list(map(length,train_rows)))
    assert torch.cuda.is_available() and first_device.type=="cuda"
    def named_trainables():
        return {**{"model."+k:p for k,p in backbone.named_parameters() if p.requires_grad},
                **{"head."+k:p for k,p in step_head.named_parameters()}}
    ck=dest/"state.pt"
    updates=0
    begin_epoch=0
    if ck.exists() and not args.smoke:
        state=torch.load(ck,map_location="cpu",weights_only=True,mmap=True)
        assert state["config"]==vars(args)
        with torch.no_grad():
            for k,p in named_trainables().items():
                p.copy_(state["weights"][k])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["random"])
        torch.set_rng_state(state["torch"])
        torch.cuda.set_rng_state(state["cuda"])
        train_rows=[train_rows[i] for i in state["order"]]
        updates=state["updates"]
        begin_epoch=state["epoch"]
        del state
    original=load_jsonl(args.train_jsonl)
    ids={r["solution_id"]:i for i,r in enumerate(original)}
    assert len(ids)==len(original)
    # --- Training loop ---
    for epoch in range(begin_epoch+1, args.epochs + 1):
        backbone.train()
        step_head.train()
        random.shuffle(train_rows)

        pbar = tqdm(range(0, len(train_rows), args.batch_solutions), desc=f"Ep{epoch} [{args.loss_type}]")
        for start in pbar:
            batch = train_rows[start : start + args.batch_solutions]
            optimizer.zero_grad(set_to_none=True)

            raw_logits = forward_batch_scores(batch, grad=True)
            valid_logits: List[torch.Tensor] = []
            valid_e: List[int] = []
            valid_teachers: List[torch.Tensor] = []
            has_teacher = True

            for rec, z_vec in zip(batch, raw_logits):
                e = int(rec["first_error_step"])
                if e > z_vec.numel():
                    continue
                valid_logits.append(z_vec)
                valid_e.append(e)
                if rec.get("teacher_written_scores"):
                    valid_teachers.append(torch.tensor(rec["teacher_written_scores"], dtype=torch.float32))
                else:
                    has_teacher = False

            if not valid_logits:
                continue

            loss = compute_verifier_loss(
                loss_type=args.loss_type,
                trace_logits=valid_logits,
                first_error_steps=valid_e,
                teacher_written_logits=valid_teachers if has_teacher else None,
                margin=args.margin,
                distill_weight=args.distill_weight,
            )
            if not torch.isfinite(loss):
                raise ValueError("nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            updates+=1
            pbar.set_postfix(loss=f"{float(loss.item()):.4f}")

        assert updates==epoch*math.ceil(len(train_rows)/args.batch_solutions)
        print("epoch",epoch,"updates",updates,"peak GiB",torch.cuda.max_memory_allocated()/2**30)
        if not args.smoke:
            tmp=dest/"state.tmp"
            torch.save(dict(weights=named_trainables(),optimizer=optimizer.state_dict(),
                       scheduler=scheduler.state_dict(), random=random.getstate(),
                       torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),
                       epoch=epoch,updates=updates,config=vars(args),
                       order=[ids[r["solution_id"]] for r in train_rows]),tmp)
            tmp.replace(ck)
            tokenizer.save_pretrained(dest/"tokenizer")
    backbone.eval()
    step_head.eval()
    optimizer.zero_grad(set_to_none=True)
    sample=train_rows[:2]
    before=torch.cat(forward_batch_scores(sample,False))
    if args.smoke:
        torch.save({"weights":named_trainables()},ck)
    state=torch.load(ck,map_location="cpu",weights_only=True,mmap=True)
    assert state["weights"].keys()==named_trainables().keys()
    with torch.no_grad():
        step_head.weight.zero_()
        for k,p in named_trainables().items():
            p.copy_(state["weights"][k])
    del state
    torch.testing.assert_close(before,torch.cat(forward_batch_scores(sample,False)),atol=1e-4,rtol=1e-4)
    print("checkpoint roundtrip PASS")
    if args.smoke:
        ck.unlink()
        return
    # --- Evaluation across all specified datasets ---
    backbone.eval()
    step_head.eval()

    def score_dataset(rows: Sequence[Dict]) -> Tuple[List[SolutionTrace], List[Dict]]:
        traces: List[SolutionTrace] = []
        pred_rows: List[Dict] = []
        for start in range(0, len(rows), args.eval_batch_size):
            batch = rows[start : start + args.eval_batch_size]
            z_list = forward_batch_scores(batch, grad=False)
            for rec, z_t in zip(batch, z_list):
                z_vec = [round(float(x), 6) for x in z_t.detach().cpu().tolist()]
                while len(z_vec) < len(rec["steps"]):
                    z_vec.append(z_vec[-1] if z_vec else 0.0)
                traces.append(
                    SolutionTrace(
                        solution_id=rec["solution_id"],
                        problem_id=rec["problem_id"],
                        step_scores=z_vec,
                        first_error_step=int(rec["first_error_step"]),
                        slice_name=rec.get("slice_name", "default"),
                    )
                )
                pred_rows.append({
                    "solution_id": rec["solution_id"],
                    "problem_id": rec["problem_id"],
                    "subset": rec.get("subset", ""),
                    "slice_name": rec.get("slice_name", "default"),
                    "first_error_step": int(rec["first_error_step"]),
                    "final_answer_correct": rec.get("final_answer_correct", None),
                    "step_scores": z_vec,
                })
        return traces, pred_rows

    results_all: Dict[str, Dict] = {}
    for ds_name, dev_path, test_path in args.eval_spec:
        dev_rows = load_jsonl(dev_path)
        test_rows = load_jsonl(test_path)

        dev_traces, dev_preds = score_dataset(dev_rows)
        t_dev = fit_sol_f1_threshold(dev_traces)
        test_traces, test_preds = score_dataset(test_rows)

        decomp = evaluate_p1_decomposition(test_traces, t_dev).to_dict()
        cis = problem_cluster_bootstrap_ci(
            test_traces,
            t_dev,
            dev_traces=dev_traces,
            refit_threshold=True,
            n_boot=args.n_boot,
            seed=args.seed,
        )
        decomp["ci95"] = cis

        # Per-subset & Right-Answer/Wrong-Process breakdown (especially for Full ProcessBench!)
        subsets = sorted({r.get("subset", "") for r in test_rows if r.get("subset")})
        if subsets:
            sub_breakdown: Dict[str, Dict[str, float]] = {}
            for sub in subsets:
                sub_tr = [tr for tr, r in zip(test_traces, test_rows) if r.get("subset") == sub]
                if sub_tr:
                    sub_m = evaluate_p1_decomposition(sub_tr, t_dev).to_dict()
                    sub_breakdown[sub] = {
                        "sol_f1": round(sub_m["sol_f1"], 2),
                        "exact_err_acc": round(sub_m["exact_err_acc"], 2),
                        "clean_acc": round(sub_m["clean_acc"], 2),
                        "t1": round(sub_m["t1_misordering"], 2),
                        "t2_over_feas": round(sub_m["t2_over_feas"], 2),
                    }
            decomp["subset_breakdown"] = sub_breakdown

        # Right-Answer / Wrong-Process (RAWP) detection rate (`Qwen Lessons` Table 7 blind spot!)
        rawp_tr = [
            tr for tr, r in zip(test_traces, test_rows)
            if tr.is_erroneous and r.get("final_answer_correct") is True
        ]
        if rawp_tr:
            rawp_exact = 100.0 * sum(
                1 for tr in rawp_tr if predict_first_error_step(tr.step_scores, t_dev) == tr.first_error_step
            ) / len(rawp_tr)
            rawp_detect = 100.0 * sum(
                1 for tr in rawp_tr if predict_first_error_step(tr.step_scores, t_dev) > 0
            ) / len(rawp_tr)
            decomp["rawp_n"] = len(rawp_tr)
            decomp["rawp_exact_acc"] = round(rawp_exact, 2)
            decomp["rawp_any_error_detect"] = round(rawp_detect, 2)

        results_all[ds_name] = decomp
        save_jsonl(dev_preds, os.path.join(args.output_dir, f"preds_{ds_name}_dev.jsonl"))
        save_jsonl(test_preds, os.path.join(args.output_dir, f"preds_{ds_name}_test.jsonl"))

    summary = {
        "model": args.model_name_or_path,
        "loss_type": args.loss_type,
        "train_jsonl": args.train_jsonl,
        "train_size": len(train_rows),
        "epochs": args.epochs,
        "batch_solutions": args.batch_solutions,
        "lr": args.lr,
        "seed": args.seed,
        "elapsed_sec": round(time.time() - t0, 1),
        "datasets": results_all,
    }
    with open(out_json+".tmp", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    os.replace(out_json+".tmp",out_json)
    print(f"[Done] {args.model_name_or_path} | {args.loss_type} | N={len(train_rows)} | seed={args.seed} ({summary['elapsed_sec']}s)")
    for ds_name, m in results_all.items():
        print(
            f"  {ds_name:18s}: @SolF1={m['sol_f1']:5.1f} | Exact={m['exact_err_acc']:5.1f} | "
            f"Clean={m['clean_acc']:5.1f} | T1={m['t1_misordering']:4.1f} | T2={m['t2_dispersion']:4.1f} | "
            f"T2/Feas={m['t2_over_feas']:4.1f}% | AUROC={m['step_auroc']:4.1f}"
        )


if __name__ == "__main__":
    main()
