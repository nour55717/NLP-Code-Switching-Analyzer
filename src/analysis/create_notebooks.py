"""Generate clean, numbered, well-documented Jupyter notebooks (01_eda through 09_comparison)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import nbformat as nbf

ROOT_DIR = Path(__file__).resolve().parents[2]
NB_DIR = ROOT_DIR / "notebooks"


def make_nb(title: str, cells: List[Tuple[str, str]]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.cells.append(nbf.v4.new_markdown_cell(f"# {title}"))
    for kind, src in cells:
        if kind == "md":
            nb.cells.append(nbf.v4.new_markdown_cell(src))
        else:
            nb.cells.append(nbf.v4.new_code_cell(src))
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    return nb


NOTEBOOK_SPECS = {
    "01_eda.ipynb": (
        "01 — Data Exploration & Cleaning Audit (Phase 1)",
        [
            ("md", "Inspects `LinCE lid_msaea`, `BAEC`, `ArSAS`, `ASTD`, `Arabizi_Transliteration`, and our self-annotated OOD set, generating cleaning audits and EDA visualizations."),
            ("code", "import json\nfrom pathlib import Path\nfrom src.analysis.run_eda import run_eda\n\neda = run_eda()\nprint('Splits:', json.dumps(eda['dataset_summary']['splits'], indent=2))"),
            ("code", "from IPython.display import Image, display\nfor fig in ['eda_label_distributions.png', 'eda_lengths_and_scripts.png', 'eda_switch_points.png']:\n    display(Image(filename=f'../figures/{fig}'))"),
        ],
    ),
    "02_preprocessing.ipynb": (
        "02 — Task-Aware Preprocessing & Franco Normalization (Phase 2)",
        [
            ("md", "Demonstrates task-aware preprocessing (preserving emojis, casing, and elongation cues) and evaluates the Franco/Arabizi normalizer on 1,969 held-out gold pairs."),
            ("code", "from src.preprocessing.cleaner import preprocess_sentence\nfrom src.normalization.arabizi import ArabiziNormalizer\nfrom src.normalization.eval_normalizer import evaluate_normalizer\n\nnorm = ArabiziNormalizer()\ntoks, _ = preprocess_sentence('el movie كانت gamda gedaaaan 😍')\nnorm_toks, infos = norm.normalize_tokens(toks)\nprint('Input :', toks)\nprint('Output:', norm_toks)"),
            ("code", "res = evaluate_normalizer()\nprint({k: v for k, v in res.items() if k != 'examples'})"),
        ],
    ),
    "03_tokenization.ipynb": (
        "03 — Tokenization & Subword Fertility Study (Phase 3)",
        [
            ("md", "Compares Model 1 `WordVocab` OOV rates (raw vs. normalized) and subword fertility across `XLM-R`, `MARBERTv2`, and `mBERT`."),
            ("code", "from IPython.display import Image, display\nfrom src.tokenization.study import run_tokenization_study\n\nstudy = run_tokenization_study()\nprint('Fertility:', study['fertility'])\ndisplay(Image(filename='../figures/tokenizer_fertility.png'))"),
        ],
    ),
    "04_model1.ipynb": (
        "04 — Model 1: From-Scratch PyTorch Transformer (Phase 4)",
        [
            ("md", "Verifies primitive-only `ScratchTransformerModel` (encoder, decoder, causal/padding/cross-attn masks, Char-CNN), runs unit tests, and inspects the self-attention heatmap."),
            ("code", "import pytest\npytest.main(['../tests/test_scratch_transformer.py', '-v'])"),
            ("code", "import json\nfrom pathlib import Path\nfrom IPython.display import Image, display\nfor task in ['lid', 'sentiment']:\n    p = Path(f'../results/model1_{task}_seed42.json')\n    if p.exists():\n        print(task, json.loads(p.read_text())['test_metrics'])\ndisplay(Image(filename='../figures/model1_attention_heatmap.png'))"),
        ],
    ),
    "05_model2.ipynb": (
        "05 — Model 2: Fine-Tuned Multilingual & Arabic Encoders (Phase 4–5)",
        [
            ("md", "Reviews 3-seed fine-tuning results and loss curves for `xlm-roberta-base`, `UBC-NLP/MARBERTv2`, and `bert-base-multilingual-cased`."),
            ("code", "import json\nfrom pathlib import Path\nmaster = json.loads(Path('../results/master_comparison.json').read_text())\nfor k, v in master.get('single_task', {}).items():\n    if k.startswith('model2'):\n        print(k, v['test_macro_f1'])"),
        ],
    ),
    "06_model3.ipynb": (
        "06 — Model 3: Shared-Encoder Multitask Learning (Phase 4–5)",
        [
            ("md", "Compares fixed loss weighting vs. learned homoscedastic uncertainty weighting for joint LID + Sentiment on shared `xlm-roberta-base`."),
            ("code", "import json\nfrom pathlib import Path\nmaster = json.loads(Path('../results/master_comparison.json').read_text())\nprint(json.dumps(master.get('multitask', {}), indent=2))"),
        ],
    ),
    "07_ablations.ipynb": (
        "07 — Controlled Ablations & Significance Tests (Phase 6)",
        [
            ("md", "2×2 factorial ablations (Franco Normalization × Char-CNN), Pre-LN vs. Post-LN, positional encoding, and paired bootstrap significance tests."),
            ("code", "import json\nfrom pathlib import Path\nabl = json.loads(Path('../results/ablations_summary.json').read_text())\nprint(json.dumps(abl, indent=2))"),
        ],
    ),
    "08_error_analysis.ipynb": (
        "08 — Error Analysis, OOD Evaluation & Qualitative Examples (Phase 7)",
        [
            ("md", "Breaks down LID performance by switch point, script, dialect (MSA vs. EA), sentence length, and OOV, plus 15 correct & 15 incorrect examples and OOD evaluation on the 360-sentence self-annotated set."),
            ("code", "import json\nfrom pathlib import Path\nfrom IPython.display import Image, display\nea = json.loads(Path('../results/full_error_analysis.json').read_text())\nprint('OOD Self-Annotated:', json.dumps(ea.get('ood_self_annotated', {}), indent=2)[:1500])\ndisplay(Image(filename='../figures/error_breakdown_lid.png'))"),
        ],
    ),
    "09_comparison.ipynb": (
        "09 — Master Model Comparison & Bonus Research (Phase 8 + B3)",
        [
            ("md", "Synthesizes the master comparison table, zero-shot transfer (Hin-En / Spa-En), switching-ratio robustness curves, and RAG evaluation."),
            ("code", "import json\nfrom pathlib import Path\nfrom IPython.display import Image, display\nbonus = json.loads(Path('../results/bonus_research.json').read_text())\nprint(json.dumps(bonus, indent=2))\ndisplay(Image(filename='../figures/robustness_switching_ratio.png'))"),
        ],
    ),
}


def build_notebooks() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    for fname, (title, cells) in NOTEBOOK_SPECS.items():
        nb = make_nb(title, cells)
        out = NB_DIR / fname
        nbf.write(nb, str(out))
        print(f"[notebook] Wrote {out}")


if __name__ == "__main__":
    build_notebooks()
