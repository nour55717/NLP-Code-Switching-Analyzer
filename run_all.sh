#!/usr/bin/env bash
set -euo pipefail

# Full reproducible pipeline for Option 1: Cross-Lingual Code-Switching Analyzer
PYTHON="${PYTHON:-python}"

echo "[1/8] Downloading public datasets..."
"$PYTHON" -m src.data.download

echo "[2/8] Running EDA & building self-annotated OOD dataset..."
"$PYTHON" -m src.analysis.run_eda

echo "[3/8] Evaluating Franco/Arabizi normalizer & tokenizer fertility..."
"$PYTHON" -m src.normalization.eval_normalizer
"$PYTHON" -m src.tokenization.study

echo "[4/8] Running unit tests (from-scratch Transformer, masks, normalization)..."
"$PYTHON" -m pytest tests/ -v

echo "[5/8] Running Model 1, Model 2, and Model 3 (3 seeds each)..."
"$PYTHON" -m src.training.run_all_experiments

echo "[6/8] Running ablations & statistical significance tests..."
"$PYTHON" -m src.training.run_ablations

echo "[7/8] Running full evaluation, error analysis, and bonus experiments..."
"$PYTHON" -m src.evaluation.run_full_eval
"$PYTHON" -m src.evaluation.run_bonus_research
"$PYTHON" -m src.rag.evaluate_rag

echo "[8/8] Generating report tables, PDF report, slides, and consistency checks..."
"$PYTHON" -m src.analysis.make_tables
"$PYTHON" -m src.analysis.build_report_pdf
"$PYTHON" -m src.analysis.build_slides
"$PYTHON" -m pytest tests/test_report_consistency.py -v

echo "Pipeline complete!"
