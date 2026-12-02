"""Run hyperparameter search (on dev) and 3-seed final experiments for Models 1, 2, and 3."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.utils.hf_env import configure_hf_cache

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"

SEEDS = [42, 123, 2024]
# Stratified cap on ArSAS sentiment training rows for heavy 12-layer encoders on 4 GB laptop GPU
# (keeps full dev=2,324 and full test=2,324 identical across all models; configurable via env).
PRETRAINED_SENT_LIMIT = int(os.environ.get("PRETRAINED_SENT_LIMIT", "5000"))


def _run_in_subprocess(kind: str, kwargs: dict) -> None:
    configure_hf_cache(offline=True)
    env = os.environ.copy()
    cmd = [sys.executable, "-m", "src.training.run_worker", "--kind", kind, "--kwargs", json.dumps(kwargs)]
    subprocess.run(cmd, env=env, check=True)


def aggregate_seed_runs(runs: List[dict], is_multitask: bool = False) -> Dict[str, object]:
    """Compute mean ± std across seeds for dev/test metrics, time, params, VRAM, and latency."""
    def stats(vals: List[float]) -> Dict[str, float]:
        arr = np.array(vals, dtype=np.float64)
        return {"mean": float(arr.mean()), "std": float(arr.std(ddof=0))}

    base = {
        "run_name": runs[0]["run_name"],
        "model_family": runs[0]["model_family"],
        "backbone": runs[0].get("backbone", "scratch_transformer"),
        "seeds": [r["seed"] for r in runs],
        "trainable_params": runs[0]["params"]["trainable_params"],
        "train_wall_sec": stats([r["train_wall_sec"] for r in runs]),
        "peak_vram_mb": stats([r["peak_vram_mb"] for r in runs]),
        "dev_inference_ms_per_sample": stats([r["dev_inference_ms_per_sample"] for r in runs]),
    }
    if is_multitask:
        base["dev_lid_macro_f1"] = stats([r["dev_lid_metrics"]["macro_f1"] for r in runs])
        base["test_lid_macro_f1"] = stats([r["test_lid_metrics"]["macro_f1"] for r in runs])
        base["test_lid_accuracy"] = stats([r["test_lid_metrics"]["accuracy"] for r in runs])
        base["dev_sent_macro_f1"] = stats([r["dev_sent_metrics"]["macro_f1"] for r in runs])
        base["test_sent_macro_f1"] = stats([r["test_sent_metrics"]["macro_f1"] for r in runs])
        base["test_sent_accuracy"] = stats([r["test_sent_metrics"]["accuracy"] for r in runs])
    else:
        base["task"] = runs[0]["task"]
        base["dev_macro_f1"] = stats([r["dev_metrics"]["macro_f1"] for r in runs])
        base["test_macro_f1"] = stats([r["test_metrics"]["macro_f1"] for r in runs])
        base["test_accuracy"] = stats([r["test_metrics"]["accuracy"] for r in runs])
        per_cls_keys = list(runs[0]["test_metrics"]["per_class_f1"].keys())
        base["test_per_class_f1"] = {
            k: stats([r["test_metrics"]["per_class_f1"][k] for r in runs]) for k in per_cls_keys
        }
    return base


def _cached_or_subproc(kind: str, result_filename: str, kwargs: dict) -> dict:
    p = RESULTS_DIR / result_filename
    if p.exists():
        print(f"[skip cached] {p.name}", flush=True)
        return json.loads(p.read_text(encoding="utf-8"))
    print(f"[run] {result_filename}", flush=True)
    _run_in_subprocess(kind, kwargs)
    return json.loads(p.read_text(encoding="utf-8"))


def run_dev_hyperparam_search() -> Dict[str, object]:
    """Controlled hyperparameter search strictly on DEV (never touches test!)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hpo_file = RESULTS_DIR / "hparam_search.json"
    if hpo_file.exists():
        print("[skip cached] hparam_search.json")
        return json.loads(hpo_file.read_text(encoding="utf-8"))

    trials = []
    m1_cached = RESULTS_DIR / "hparam_m1.json"
    if m1_cached.exists():
        trials.extend(json.loads(m1_cached.read_text(encoding="utf-8"))["trials"])
    else:
        m1_grid = [
            {"d_model": 128, "n_heads": 4, "n_layers": 2, "d_ff": 256, "lr": 5e-4, "dropout": 0.2},
            {"d_model": 192, "n_heads": 6, "n_layers": 3, "d_ff": 512, "lr": 5e-4, "dropout": 0.2},
            {"d_model": 192, "n_heads": 6, "n_layers": 3, "d_ff": 512, "lr": 3e-4, "dropout": 0.3},
            {"d_model": 256, "n_heads": 8, "n_layers": 4, "d_ff": 512, "lr": 3e-4, "dropout": 0.2},
        ]
        for idx, hp in enumerate(m1_grid):
            res = _cached_or_subproc(
                "scratch",
                f"hparam_m1_{idx}_lid_seed42.json",
                {
                    "task": "lid", "seed": 42, "run_name": f"hparam_m1_{idx}",
                    "d_model": hp["d_model"], "n_heads": hp["n_heads"], "n_layers": hp["n_layers"],
                    "d_ff": hp["d_ff"], "dropout": hp["dropout"], "lr": hp["lr"], "epochs": 10, "eval_test": False,
                },
            )
            trials.append({"model": "model1_lid", "hp": hp, "dev_macro_f1": res["dev_metrics"]["macro_f1"]})

    for lr in [3e-5, 5e-5, 8e-5]:
        res = _cached_or_subproc(
            "pretrained",
            f"hparam_xlmr_lr{lr}_lid_seed42.json",
            {
                "model_name": "xlm-roberta-base", "task": "lid", "seed": 42,
                "run_name": f"hparam_xlmr_lr{lr}", "lr": lr, "epochs": 3,
                "batch_size": 16, "grad_accum_steps": 1, "max_len": 96, "eval_test": False,
            },
        )
        trials.append({"model": "model2_xlmr_lid", "hp": {"lr": lr}, "dev_macro_f1": res["dev_metrics"]["macro_f1"]})

    for lw in [(1.0, 1.0), (1.5, 1.0), (1.0, 1.5)]:
        res = _cached_or_subproc(
            "multitask",
            f"hparam_m3_{lw[0]}_{lw[1]}_seed42.json",
            {
                "model_name": "xlm-roberta-base", "seed": 42, "run_name": f"hparam_m3_{lw[0]}_{lw[1]}",
                "loss_weighting": "fixed", "lambda_lid": lw[0], "lambda_sent": lw[1],
                "epochs": 2, "batch_size": 16, "grad_accum_steps": 1, "max_len": 72,
                "limit_sent_train": PRETRAINED_SENT_LIMIT, "eval_test": False,
            },
        )
        trials.append(
            {
                "model": "model3_multitask",
                "hp": {"lambda_lid": lw[0], "lambda_sent": lw[1]},
                "dev_lid_f1": res["dev_lid_metrics"]["macro_f1"],
                "dev_sent_f1": res["dev_sent_metrics"]["macro_f1"],
                "dev_avg_f1": 0.5 * (res["dev_lid_metrics"]["macro_f1"] + res["dev_sent_metrics"]["macro_f1"]),
            }
        )

    best_m1 = max([t for t in trials if t["model"] == "model1_lid"], key=lambda x: x["dev_macro_f1"])
    best_m2 = max([t for t in trials if t["model"] == "model2_xlmr_lid"], key=lambda x: x["dev_macro_f1"])
    best_m3 = max([t for t in trials if t["model"] == "model3_multitask"], key=lambda x: x["dev_avg_f1"])

    out = {"trials": trials, "best_m1": best_m1, "best_m2": best_m2, "best_m3": best_m3}
    hpo_file.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_all() -> Dict[str, object]:
    """Execute dev HPO + 3-seed final runs across all models."""
    hpo = run_dev_hyperparam_search()
    m1_hp = hpo["best_m1"]["hp"]
    m2_lr = hpo["best_m2"]["hp"]["lr"]
    m3_hp = hpo["best_m3"]["hp"]

    master: Dict[str, object] = {"single_task": {}, "multitask": {}, "config_notes": {"pretrained_sent_limit": PRETRAINED_SENT_LIMIT}}

    # Model 1 (From-Scratch Transformer) - LID & Sentiment across 3 seeds
    for task in ["lid", "sentiment"]:
        runs = [
            _cached_or_subproc(
                "scratch",
                f"model1_{task}_seed{s}.json",
                {
                    "task": task, "seed": s, "run_name": "model1",
                    "d_model": m1_hp["d_model"], "n_heads": m1_hp["n_heads"], "n_layers": m1_hp["n_layers"],
                    "d_ff": m1_hp["d_ff"], "dropout": m1_hp["dropout"], "lr": m1_hp["lr"], "epochs": 18,
                    "use_franco_normalization": True, "use_char_features": True, "eval_test": True,
                },
            )
            for s in SEEDS
        ]
        master["single_task"][f"model1_{task}"] = aggregate_seed_runs(runs)

    # Model 2 (Fine-tuned Pretrained Encoders) - XLM-R, MARBERTv2, mBERT
    backbones = [
        ("model2_xlmr", "xlm-roberta-base"),
        ("model2_marbert", "UBC-NLP/MARBERTv2"),
        ("model2_mbert", "bert-base-multilingual-cased"),
    ]
    for run_prefix, model_id in backbones:
        for task in ["lid", "sentiment"]:
            n_ep = 5 if task == "lid" else 3
            max_l = 96 if task == "lid" else 72
            lim_tr = None if task == "lid" else PRETRAINED_SENT_LIMIT
            runs = [
                _cached_or_subproc(
                    "pretrained",
                    f"{run_prefix}_{task}_seed{s}.json",
                    {
                        "model_name": model_id, "task": task, "seed": s, "run_name": run_prefix,
                        "lr": m2_lr, "epochs": n_ep, "batch_size": 16, "grad_accum_steps": 1,
                        "max_len": max_l, "limit_train": lim_tr, "use_franco_normalization": True, "eval_test": True,
                    },
                )
                for s in SEEDS
            ]
            master["single_task"][f"{run_prefix}_{task}"] = aggregate_seed_runs(runs)

    # Model 3 (Multitask Shared Encoder): Fixed weights vs Uncertainty weighting
    m3_fixed_runs = [
        _cached_or_subproc(
            "multitask",
            f"model3_fixed_seed{s}.json",
            {
                "model_name": "xlm-roberta-base", "seed": s, "run_name": "model3_fixed",
                "loss_weighting": "fixed", "lambda_lid": m3_hp["lambda_lid"], "lambda_sent": m3_hp["lambda_sent"],
                "lr": m2_lr, "epochs": 3, "batch_size": 16, "grad_accum_steps": 1, "max_len": 72,
                "limit_sent_train": PRETRAINED_SENT_LIMIT, "eval_test": True,
            },
        )
        for s in SEEDS
    ]
    master["multitask"]["model3_fixed"] = aggregate_seed_runs(m3_fixed_runs, is_multitask=True)

    m3_unc_runs = [
        _cached_or_subproc(
            "multitask",
            f"model3_uncertainty_seed{s}.json",
            {
                "model_name": "xlm-roberta-base", "seed": s, "run_name": "model3_uncertainty",
                "loss_weighting": "uncertainty", "lr": m2_lr, "epochs": 3, "batch_size": 16,
                "grad_accum_steps": 1, "max_len": 72, "limit_sent_train": PRETRAINED_SENT_LIMIT, "eval_test": True,
            },
        )
        for s in SEEDS
    ]
    master["multitask"]["model3_uncertainty"] = aggregate_seed_runs(m3_unc_runs, is_multitask=True)

    (RESULTS_DIR / "master_comparison.json").write_text(
        json.dumps(master, indent=2), encoding="utf-8"
    )
    print("[run_all_experiments complete] Saved results/master_comparison.json")
    return master


if __name__ == "__main__":
    run_all()
