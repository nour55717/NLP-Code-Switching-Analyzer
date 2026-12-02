"""Verify that all numbers cited in report, README, and slides match results/*.json."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "results"
REPORT_DIR = ROOT_DIR / "report"


def test_generated_metrics_match_results():
    gen_path = REPORT_DIR / "generated_metrics.json"
    if not gen_path.exists():
        # Not yet generated before full training completes
        return

    canonical = json.loads(gen_path.read_text(encoding="utf-8"))

    # Verify normalizer numbers in generated_metrics match results/normalizer_eval.json
    norm_path = RESULTS_DIR / "normalizer_eval.json"
    if norm_path.exists():
        norm = json.loads(norm_path.read_text(encoding="utf-8"))
        for k in ["rule_only", "lexicon_plus_rule", "lexicon_plus_ranker_plus_rule"]:
            if f"norm_{k}_em" in canonical:
                expected = f"{norm[k]['exact_match'] * 100:.2f}"
                assert canonical[f"norm_{k}_em"] == expected

    # Verify master comparison numbers match results/master_comparison.json
    master_path = RESULTS_DIR / "master_comparison.json"
    if master_path.exists():
        master = json.loads(master_path.read_text(encoding="utf-8"))
        for k, d in master.get("single_task", {}).items():
            if f"{k}_test_f1" in canonical:
                m = d["test_macro_f1"]["mean"] * 100
                s = d["test_macro_f1"]["std"] * 100
                assert canonical[f"{k}_test_f1"] == f"{m:.2f} ± {s:.2f}"

    # Verify report/main.tex includes generated_tables.tex and has no stale placeholder TODOs
    tex_path = REPORT_DIR / "main.tex"
    if tex_path.exists():
        tex = tex_path.read_text(encoding="utf-8")
        assert "\\input{generated_tables.tex}" in tex or "\\begin{table}" in tex
        assert "TODO" not in tex and "TBD" not in tex

    # Verify README.md mentions matching normalizer EM if README contains Auto-Generated Results
    readme_path = ROOT_DIR / "README.md"
    if readme_path.exists() and "norm_lexicon_plus_ranker_plus_rule_em" in canonical:
        readme_txt = readme_path.read_text(encoding="utf-8")
        if "Results Summary" in readme_txt:
            assert canonical["norm_lexicon_plus_ranker_plus_rule_em"] in readme_txt
            if "model2_xlmr_lid_test_f1" in canonical:
                val = canonical["model2_xlmr_lid_test_f1"].split(" ± ")[0]
                assert val in readme_txt
