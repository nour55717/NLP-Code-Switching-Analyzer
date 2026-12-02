"""Phase 6: Controlled ablations across 3 seeds + paired bootstrap significance tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from src.data.datasets import LID_LABELS, PROCESSED_DIR, SENT_LABELS, load_jsonl
from src.evaluation.metrics import paired_bootstrap_test
from src.training.run_all_experiments import (
    PRETRAINED_SENT_LIMIT,
    RESULTS_DIR,
    SEEDS,
    _cached_or_subproc,
    aggregate_seed_runs,
)


def run_ablations() -> Dict[str, object]:
    """Run 2x2 factorial ablations (Franco Norm x Char-CNN) + Pre/Post-LN + Norm on XLM-R/Multitask."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    hpo_path = RESULTS_DIR / "hparam_search.json"
    if hpo_path.exists():
        hpo = json.loads(hpo_path.read_text(encoding="utf-8"))
        m1_hp = hpo["best_m1"]["hp"]
        m2_lr = hpo["best_m2"]["hp"]["lr"]
    else:
        m1_hp = {"d_model": 192, "n_heads": 6, "n_layers": 3, "d_ff": 512, "dropout": 0.2, "lr": 5e-4}
        m2_lr = 3e-5

    ablations: Dict[str, object] = {"model1_2x2": {}, "model1_arch": {}, "pretrained_norm_ablation": {}, "significance": {}}

    # 1. Full 2x2 Factorial on Model 1 (LID + Sentiment): Normalization (T/F) x Char-CNN (T/F)
    combos = [
        ("normT_charT", True, True),
        ("normT_charF", True, False),
        ("normF_charT", False, True),
        ("normF_charF", False, False),
    ]
    for tag, use_norm, use_char in combos:
        for task in ["lid", "sentiment"]:
            runs = []
            for s in SEEDS:
                existing = RESULTS_DIR / f"model1_{task}_seed{s}.json"
                abl_existing = RESULTS_DIR / f"abl_m1_{tag}_{task}_seed{s}.json"
                if use_norm and use_char and existing.exists():
                    runs.append(json.loads(existing.read_text(encoding="utf-8")))
                else:
                    runs.append(
                        _cached_or_subproc(
                            "scratch",
                            f"abl_m1_{tag}_{task}_seed{s}.json",
                            {
                                "task": task, "seed": s, "run_name": f"abl_m1_{tag}",
                                "d_model": m1_hp["d_model"], "n_heads": m1_hp["n_heads"],
                                "n_layers": m1_hp["n_layers"], "d_ff": m1_hp["d_ff"],
                                "dropout": m1_hp["dropout"], "lr": m1_hp["lr"], "epochs": 18,
                                "use_franco_normalization": use_norm, "use_char_features": use_char, "eval_test": True,
                            },
                        )
                    )
            ablations["model1_2x2"][f"{tag}_{task}"] = aggregate_seed_runs(runs)

    # 2. Architectural ablations on Model 1 LID: Post-LN vs Pre-LN, and no positional encoding
    post_ln_runs = [
        _cached_or_subproc(
            "scratch",
            f"abl_m1_postln_lid_seed{s}.json",
            {
                "task": "lid", "seed": s, "run_name": "abl_m1_postln",
                "d_model": m1_hp["d_model"], "n_heads": m1_hp["n_heads"], "n_layers": m1_hp["n_layers"],
                "d_ff": m1_hp["d_ff"], "dropout": m1_hp["dropout"], "lr": m1_hp["lr"],
                "epochs": 18, "norm_first": False,
                "use_franco_normalization": True, "use_char_features": True, "eval_test": True,
            },
        )
        for s in SEEDS
    ]
    ablations["model1_arch"]["post_ln_lid"] = aggregate_seed_runs(post_ln_runs)

    nopos_runs = [
        _cached_or_subproc(
            "scratch",
            f"abl_m1_nopos_lid_seed{s}.json",
            {
                "task": "lid", "seed": s, "run_name": "abl_m1_nopos",
                "d_model": m1_hp["d_model"], "n_heads": m1_hp["n_heads"], "n_layers": m1_hp["n_layers"],
                "d_ff": m1_hp["d_ff"], "dropout": m1_hp["dropout"], "lr": m1_hp["lr"],
                "epochs": 18, "pos_encoding": "none",
                "use_franco_normalization": True, "use_char_features": True, "eval_test": True,
            },
        )
        for s in SEEDS
    ]
    ablations["model1_arch"]["no_pos_enc_lid"] = aggregate_seed_runs(nopos_runs)

    # 3. Franco Normalization ablation on Model 2 (XLM-R) & Model 3 (Multitask)
    for task in ["lid", "sentiment"]:
        n_ep = 5 if task == "lid" else 3
        max_l = 96 if task == "lid" else 72
        lim_tr = None if task == "lid" else PRETRAINED_SENT_LIMIT
        xlmr_nonorm = [
            _cached_or_subproc(
                "pretrained",
                f"abl_xlmr_nonorm_{task}_seed{s}.json",
                {
                    "model_name": "xlm-roberta-base", "task": task, "seed": s,
                    "run_name": "abl_xlmr_nonorm", "lr": m2_lr, "epochs": n_ep,
                    "batch_size": 16, "grad_accum_steps": 1, "max_len": max_l,
                    "limit_train": lim_tr, "use_franco_normalization": False, "eval_test": True,
                },
            )
            for s in SEEDS
        ]
        ablations["pretrained_norm_ablation"][f"xlmr_no_norm_{task}"] = aggregate_seed_runs(xlmr_nonorm)

    m3_nonorm = [
        _cached_or_subproc(
            "multitask",
            f"abl_m3_nonorm_seed{s}.json",
            {
                "model_name": "xlm-roberta-base", "seed": s, "run_name": "abl_m3_nonorm",
                "lr": m2_lr, "epochs": 3, "batch_size": 16, "grad_accum_steps": 1,
                "max_len": 72, "limit_sent_train": PRETRAINED_SENT_LIMIT,
                "use_franco_normalization": False, "eval_test": True,
            },
        )
        for s in SEEDS
    ]
    ablations["pretrained_norm_ablation"]["model3_no_norm"] = aggregate_seed_runs(m3_nonorm, is_multitask=True)

    # 4. Paired bootstrap significance on seed=42 test predictions
    def load_flat_preds(prefix: str, task: str):
        p = RESULTS_DIR / f"{prefix}_{task}_seed42_preds.json"
        if not p.exists():
            return None, None
        d = json.loads(p.read_text(encoding="utf-8"))
        if task == "lid":
            return [x for s in d["golds"] for x in s], [x for s in d["preds"] for x in s]
        return d["golds"], d["preds"]

    g_lid, p_base = load_flat_preds("abl_m1_normF_charF", "lid")
    _, p_char = load_flat_preds("abl_m1_normF_charT", "lid")
    _, p_both = load_flat_preds("model1", "lid")
    if g_lid and p_base and p_char:
        ablations["significance"]["m1_lid_char_gain"] = paired_bootstrap_test(g_lid, p_base, p_char, LID_LABELS)
    if g_lid and p_base and p_both:
        ablations["significance"]["m1_lid_norm_plus_char_gain"] = paired_bootstrap_test(g_lid, p_base, p_both, LID_LABELS)

    g_s, ps_no = load_flat_preds("abl_xlmr_nonorm", "sentiment")
    _, ps_yes = load_flat_preds("model2_xlmr", "sentiment")
    if g_s and ps_no and ps_yes:
        ablations["significance"]["xlmr_sent_norm_gain"] = paired_bootstrap_test(
            g_s, ps_no, ps_yes, list(range(len(SENT_LABELS)))
        )

    (RESULTS_DIR / "ablations_summary.json").write_text(
        json.dumps(ablations, indent=2), encoding="utf-8"
    )
    print("[ablations complete] Saved results/ablations_summary.json")
    return ablations


if __name__ == "__main__":
    run_ablations()
