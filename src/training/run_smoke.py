"""Fast smoke test target (`make smoke`): verifies end-to-end pipeline in < 2 minutes."""

from __future__ import annotations

import json
from pathlib import Path

from src.data.datasets import PROCESSED_DIR, build_all_processed_splits
from src.data.self_annotated import build_self_annotated_dataset
from src.normalization.eval_normalizer import evaluate_normalizer
from src.training.trainer import train_and_eval_scratch

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"


def run_smoke() -> None:
    print("[smoke 1/4] Building processed splits...")
    if not (PROCESSED_DIR / "lid_train.jsonl").exists():
        build_all_processed_splits()

    print("[smoke 2/4] Building self-annotated sample & IAA...")
    build_self_annotated_dataset(seed=42)

    print("[smoke 3/4] Evaluating Franco normalizer...")
    evaluate_normalizer()

    print("[smoke 4/4] Training tiny Model 1 on subset (LID + Sentiment)...")
    res_lid = train_and_eval_scratch(
        task="lid",
        seed=42,
        run_name="smoke_model1",
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        dropout=0.1,
        max_len=64,
        min_freq=1,
        epochs=2,
        batch_size=16,
        lr=1e-3,
        limit_train=120,
        limit_eval=60,
    )
    res_sent = train_and_eval_scratch(
        task="sentiment",
        seed=42,
        run_name="smoke_model1",
        d_model=64,
        n_heads=4,
        n_layers=2,
        d_ff=128,
        dropout=0.1,
        max_len=64,
        min_freq=1,
        epochs=2,
        batch_size=16,
        lr=1e-3,
        limit_train=160,
        limit_eval=60,
    )
    summary = {
        "smoke_lid_test_macro_f1": res_lid["test_metrics"]["macro_f1"],
        "smoke_sent_test_macro_f1": res_sent["test_metrics"]["macro_f1"],
    }
    (RESULTS_DIR / "smoke_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[smoke PASS]", json.dumps(summary, indent=2))


if __name__ == "__main__":
    run_smoke()
