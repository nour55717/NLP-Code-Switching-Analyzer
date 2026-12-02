# Cross-Lingual Code-Switching Analyzer (Arabic · Franco/Arabizi · English)

**NLP Final Project — Option 1**

A complete, end-to-end NLP system for social-media text mixing **Arabic script** (MSA + Egyptian dialect), **Franco/Arabizi** (e.g., `3ayez`, `7aga`, `gamda gedan`), and **English**, performing:
1. **Token-level Language Identification (LID):** `AR` / `EN` / `OTHER_NE`
2. **Aligned Franco & Dialect Normalization:** Arabic-script transliteration preserving 1-to-1 token alignment
3. **Sentence-level Sentiment Classification:** `Negative` / `Neutral` / `Positive`

---

## Repository Structure

```text
.
├── configs/                  # Fixed-seed YAML experiment configs (smoke, model1, model2, model3)
├── data/
│   ├── raw/                  # Downloaded raw datasets (gitignored; fetched via src/data/download.py)
│   ├── processed/            # Cleaned train/dev/test splits & Arabizi lexicon (gitignored)
│   └── self_annotated/       # 360-sentence Ar-Franco-En OOD dataset + IAA subset + DATASET_CARD.md
├── docs/                     # DECISIONS.md, CITATIONS.md, CONTRIBUTIONS.md, UNDERSTANDING_GUIDE.md, QA_PREP.md, app_docs/
├── figures/                  # Generated EDA, fertility, loss curves, attention maps, and error plots
├── notebooks/                # 00_colab_gpu_runner + 01_eda through 09_comparison
├── report/                   # main.tex, auto-generated generated_tables.tex, NLP_Final_Report.pdf
├── results/                  # All metrics saved deterministically per seed (results/*.json)
├── slides/                   # NLP_Project_Presentation.pptx + DEMO_SCRIPT.md
├── src/
│   ├── data/                 # Download, cleaning, splitting, self-annotated dataset & IAA
│   ├── preprocessing/        # Task-aware cleaner (preserves emojis, casing, elongation)
│   ├── normalization/        # Hybrid lexicon + candidate ranker + rule-based Arabizi normalizer
│   ├── tokenization/         # Train-only WordVocab/CharVocab + subword fertility study
│   ├── models/               # Model 1 (from-scratch primitives), Model 2 (HF), Model 3 (multitask)
│   ├── training/             # Unified trainer, HPO, 3-seed runners, 2x2 ablations, smoke test
│   ├── evaluation/           # Metrics, paired bootstrap, switch-point/script/dialect error analysis, B3
│   ├── analysis/             # EDA, auto-table generator, PDF report & slide builders
│   ├── app/                  # Interactive Streamlit application (Bonus B1)
│   └── rag/                  # Grounded FAISS + Multilingual MiniLM documentation assistant (Bonus B2)
└── tests/                    # Unit tests for scratch Transformer, masks, normalization, report consistency
```

---

## Environment Setup & Hardware

- **Tested Hardware:** Windows 11, 16-core CPU, 15.68 GB RAM, NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM); Colab/Kaggle T4 GPU notebook included (`notebooks/00_colab_gpu_runner.ipynb`).
- **Fixed Seeds:** `42`, `123`, `2024` via `src/utils/seed.py` (`set_seed()`).

```bash
pip install -r requirements.txt
# Or via Conda:
conda env create -f environment.yml && conda activate nlp-codeswitch
```

---

## Reproducing Everything

| Step | Command | Expected Runtime | Output |
|---|---|---|---|
| **1. Download datasets** | `python -m src.data.download` | ~30 sec | `data/raw/*` + `manifest.json` |
| **2. Smoke test** | `make smoke` (`python -m src.training.run_smoke`) | < 2 min | `results/smoke_summary.json` |
| **3. Unit tests** | `python -m pytest tests/ -v` | ~15 sec | All Transformer, mask & norm tests |
| **4. EDA & Tokenizer study** | `python -m src.analysis.run_eda && python -m src.tokenization.study` | ~1 min | `figures/eda_*.png`, `tokenizer_fertility.png` |
| **5. Train all models (3 seeds)** | `python -m src.training.run_all_experiments` | ~25–45 min (GPU) | `results/master_comparison.json` |
| **6. Run 2×2 & arch ablations** | `python -m src.training.run_ablations` | ~15–25 min (GPU) | `results/ablations_summary.json` |
| **7. Error analysis & B3 bonus** | `python -m src.evaluation.run_full_eval && python -m src.evaluation.run_bonus_research` | ~3 min | `results/full_error_analysis.json`, `bonus_research.json` |
| **8. RAG eval & Report/Slides** | `python -m src.rag.evaluate_rag && python -m src.analysis.make_tables && python -m src.analysis.build_report_pdf && python -m src.analysis.build_slides` | ~1 min | `report/NLP_Final_Report.pdf`, `slides/NLP_Project_Presentation.pptx` |
| **9. Launch Interactive App** | `make app` (`python -m streamlit run src/app/streamlit_app.py`) | Interactive | Web UI + Documentation RAG |

Or run the entire pipeline end-to-end with `bash run_all.sh`.

---

## Results Summary

All numbers below are auto-logged in `results/*.json` (mean ± std over seeds `42`, `123`, `2024`; verified by `tests/test_report_consistency.py`).

### Main Models (Test Set)

| Model | LID Macro-F1 (%) | LID Acc (%) | Sentiment Macro-F1 (%) | Sentiment Acc (%) | Trainable Params |
|---|---|---|---|---|---|
| **Model 1** (Scratch Transformer + Char-CNN) | `84.44 ± 0.43` | `91.63 ± 0.11` | `74.55 ± 0.43` | `76.31 ± 0.21` | `1.1M` / `3.0M` |
| **Model 2** (`bert-base-multilingual-cased`) | `91.55 ± 0.24` | `95.59 ± 0.14` | `76.93 ± 0.38` | `78.60 ± 0.54` | `85.6M` × 2 |
| **Model 2** (`xlm-roberta-base`) | `92.23 ± 0.21` | `96.02 ± 0.14` | `79.90 ± 0.23` | `81.00 ± 0.26` | `85.6M` × 2 |
| **Model 2** (`UBC-NLP/MARBERTv2`) | **`93.61 ± 0.08`** | **`96.76 ± 0.07`** | **`83.92 ± 0.32`** | **`84.87 ± 0.26`** | `85.6M` × 2 |
| **Model 3** (Multitask XLM-R, Fixed) | `90.99 ± 0.58` | `95.33 ± 0.24` | `79.64 ± 0.61` | `80.77 ± 0.62` | `85.6M` (shared) |
| **Model 3** (Multitask XLM-R, Uncertainty) | `91.15 ± 0.12` | `95.36 ± 0.04` | `79.86 ± 0.31` | `80.92 ± 0.26` | `85.6M` (shared) |

*(Note: Pretrained Sentiment & Multitask encoders trained with `PRETRAINED_SENT_LIMIT=5000` stratified rows on 4 GB RTX 3050 Ti VRAM with frozen half-precision embeddings and `Adafactor`; all models evaluated on identical full `dev=2,324` and `test=2,324` splits.)*

### Franco/Arabizi Normalizer (`1,969` Held-Out Gold Pairs)
- Rule-Based Baseline: **29.51%** Exact Match (`22.22%` CER)
- Verified Lexicon + Rules: **30.07%** Exact Match (`22.02%` CER)
- Lexicon + Candidate Ranker + Rules: **34.23%** Exact Match (`20.12%` CER)

### Key Highlights (OOD, Ablations & Bonus)
- **Model 1 Char-CNN Ablation:** Adding Char-CNN increases LID Macro-F1 from `69.86 ± 0.38%` to `85.54 ± 0.09%` (`+15.68 pp`, paired bootstrap `p = 0.001`).
- **OOD Self-Annotated Ar–Franco–En (`360` sentences, κ_LID=`0.9468`, κ_Sent=`0.9093`):** MARBERTv2 reaches **79.11%** LID F1 and **91.72%** Sentiment F1.
- **Documentation RAG (`18` queries):** **100.0%** Hit@3, **100.0%** in-scope groundedness, and **100.0%** out-of-scope abstention.

---

## Team Contributions

See [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md) for the ownership table across all 5 model-building and experimentation areas.

## AI-Tool Use Declaration

Generative AI coding and writing assistants were used as pair-programming tools to accelerate repository scaffolding, unit-test drafting, and LaTeX formatting/proofreading. All architectural decisions, experimental runs, data annotations, and analyses were executed, verified, and reviewed by the team; all reported metrics are generated directly from logged experimental runs (`results/*.json`), and every team member takes full responsibility for understanding and defending all submitted code and results. See [`docs/AI_USE_DECLARATION.md`](docs/AI_USE_DECLARATION.md).
