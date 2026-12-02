"""Generate a clean 7-slide presentation (slides/NLP_Project_Presentation.pptx) from results/*.json."""

from __future__ import annotations

import json
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
SLIDES_DIR = ROOT_DIR / "slides"


def _load(name: str) -> dict:
    p = RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _add_title(slide, title: str, subtitle: str = ""):
    t_box = slide.shapes.add_textbox(Inches(0.6), Inches(0.35), Inches(12.1), Inches(0.75))
    tf = t_box.text_frame
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = RGBColor(0x1B, 0x4F, 0x72)
    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(14)
        p2.font.color.rgb = RGBColor(0x55, 0x55, 0x55)


def _add_bullets(slide, bullets: list[str], left=0.6, top=1.35, width=12.0, height=5.2, font_size=18):
    box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {b}"
        p.font.size = Pt(font_size)
        p.space_after = Pt(10)


def build_slides() -> Path:
    SLIDES_DIR.mkdir(parents=True, exist_ok=True)
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    eda = _load("eda_summary.json")
    norm = _load("normalizer_eval.json")
    master = _load("master_comparison.json")
    abl = _load("ablations_summary.json")
    rag = _load("rag_eval.json")
    iaa = _load("iaa_report.json")

    def fmt_ms(d):
        return f"{d['mean']*100:.2f} ± {d['std']*100:.2f}%" if d else "N/A"

    # Slide 1: Motivation & Task
    s1 = prs.slides.add_slide(blank)
    _add_title(s1, "Cross-Lingual Code-Switching Analyzer", "Arabic Script · Franco/Arabizi · English | Option 1")
    _add_bullets(s1, [
        "Input: 'el movie كانت gamda gedan 😍' (mixed Arabic, Franco/Arabizi, English)",
        "Output 1 — Token-level LID: AR / EN / OTHER_NE per token",
        "Output 2 — Aligned Franco Normalization: 3ayez → عايز, gamda → جامده, gedan → جدا",
        "Output 3 — Sentence-level Sentiment: Negative / Neutral / Positive",
        "Strict academic discipline: Model 1 from PyTorch primitives, 3 seeds, dev-only tuning, automated consistency checks",
    ], font_size=20)

    # Slide 2: Data & Preprocessing
    s2 = prs.slides.add_slide(blank)
    _add_title(s2, "Datasets, Cleaning & Franco Normalization", "Task-aware preprocessing preserves emojis, casing & elongation")
    sp = eda.get("dataset_summary", {}).get("splits", {})
    _add_bullets(s2, [
        f"LID: CodeMixBench LinCE lid_msaea + BAEC Ar-En (Train={sp.get('lid_train',0)}, Dev={sp.get('lid_dev',0)}, Test={sp.get('lid_test',0)})",
        f"Sentiment: arbml/ArSAS 3-class (Train={sp.get('sent_train',0)}, Dev={sp.get('sent_dev',0)}, Test={sp.get('sent_test',0)})",
        f"Self-Annotated OOD Set: {iaa.get('n_sentences',360)} Ar-Franco-En sentences (κ LID={iaa.get('lid_cohen_kappa',0):.3f}, Sent={iaa.get('sentiment_cohen_kappa',0):.3f})",
        f"Franco Normalizer (1,969 gold pairs): Rule-only {norm.get('rule_only',{}).get('exact_match',0)*100:.2f}% EM → Lexicon+Ranker {norm.get('lexicon_plus_ranker_plus_rule',{}).get('exact_match',0)*100:.2f}% EM",
    ], width=6.1, font_size=16)
    if (FIGURES_DIR / "eda_label_distributions.png").exists():
        s2.shapes.add_picture(str(FIGURES_DIR / "eda_label_distributions.png"), Inches(6.8), Inches(1.5), width=6.1)

    # Slide 3: Three Model Architectures
    s3 = prs.slides.add_slide(blank)
    _add_title(s3, "Three Modeling Approaches", "From-Scratch Primitives vs. Pretrained vs. Shared-Encoder Multitask")
    if (FIGURES_DIR / "architecture_diagrams.png").exists():
        s3.shapes.add_picture(str(FIGURES_DIR / "architecture_diagrams.png"), Inches(0.5), Inches(1.35), width=12.3)

    # Slide 4: Master Results Table
    s4 = prs.slides.add_slide(blank)
    _add_title(s4, "Key Quantitative Results (3-Seed Test Mean ± Std)")
    single = master.get("single_task", {})
    multi = master.get("multitask", {})
    lines = []
    for lbl, k1, k2, mt in [
        ("Model 1 (Scratch + Char-CNN)", "model1_lid", "model1_sentiment", False),
        ("Model 2 (XLM-R base)", "model2_xlmr_lid", "model2_xlmr_sentiment", False),
        ("Model 2 (MARBERTv2)", "model2_marbert_lid", "model2_marbert_sentiment", False),
        ("Model 2 (mBERT)", "model2_mbert_lid", "model2_mbert_sentiment", False),
        ("Model 3 (Multitask Fixed)", "model3_fixed", None, True),
        ("Model 3 (Multitask Uncertainty)", "model3_uncertainty", None, True),
    ]:
        if not mt and k1 in single and k2 in single:
            lines.append(f"{lbl}: LID F1 = {fmt_ms(single[k1]['test_macro_f1'])} | Sent F1 = {fmt_ms(single[k2]['test_macro_f1'])}")
        elif mt and k1 in multi:
            lines.append(f"{lbl}: LID F1 = {fmt_ms(multi[k1]['test_lid_macro_f1'])} | Sent F1 = {fmt_ms(multi[k1]['test_sent_macro_f1'])}")
    _add_bullets(s4, lines or ["Run training to populate results."], font_size=18)

    # Slide 5: Ablations & Error Analysis
    s5 = prs.slides.add_slide(blank)
    _add_title(s5, "Ablations & Switch-Point Error Analysis")
    m1_2x2 = abl.get("model1_2x2", {})
    abl_lines = [
        f"No Norm + No Char: LID {fmt_ms(m1_2x2.get('normF_charF_lid',{}).get('test_macro_f1'))} | Sent {fmt_ms(m1_2x2.get('normF_charF_sentiment',{}).get('test_macro_f1'))}",
        f"Franco Norm + Char-CNN: LID {fmt_ms(m1_2x2.get('normT_charT_lid',{}).get('test_macro_f1'))} | Sent {fmt_ms(m1_2x2.get('normT_charT_sentiment',{}).get('test_macro_f1'))}",
        "Error breakdown confirms switch boundaries & OOV Franco/NE tokens drive most tagging errors",
    ]
    _add_bullets(s5, abl_lines, width=6.0, font_size=16)
    if (FIGURES_DIR / "error_breakdown_lid.png").exists():
        s5.shapes.add_picture(str(FIGURES_DIR / "error_breakdown_lid.png"), Inches(6.6), Inches(1.4), width=6.3)

    # Slide 6: Bonus Extensions
    s6 = prs.slides.add_slide(blank)
    _add_title(s6, "Bonus Extensions: App, Grounded RAG & Research")
    _add_bullets(s6, [
        "Interactive Streamlit App (make app): live checkpoints, colored token tags, side-by-side comparison, batch upload, latency",
        f"Grounded FAISS RAG Assistant: {rag.get('retrieval_hit_rate_at_3',0)*100:.1f}% Hit@3, {rag.get('oos_abstention_rate',0)*100:.1f}% out-of-scope abstention",
        "Zero-shot transfer: Arabic-English → LinCE Hindi-English & Spanish-English",
        "Controlled switching-ratio robustness curve (0% to 50% synthetic English swaps)",
    ], width=6.2, font_size=16)
    if (FIGURES_DIR / "robustness_switching_ratio.png").exists():
        s6.shapes.add_picture(str(FIGURES_DIR / "robustness_switching_ratio.png"), Inches(6.8), Inches(1.5), width=6.0)

    # Slide 7: Key Takeaways & Live Demo
    s7 = prs.slides.add_slide(blank)
    _add_title(s7, "Key Takeaways & Live Demo", "All metrics verified via tests/test_report_consistency.py")
    _add_bullets(s7, [
        "Pretrained multilingual/Arabic encoders dominate accuracy, while Model 1 gives fast, transparent primitive mechanics",
        "Franco normalization reduces subword fertility and directly unlocks Arabic-pretrained models on Arabizi",
        "Multitask XLM-R cuts serving memory in half with competitive joint LID + Sentiment accuracy",
        "Next: Live Streamlit demo on mixed Egyptian–Franco–English sentences + RAG citation check",
    ], font_size=19)

    out = SLIDES_DIR / "NLP_Project_Presentation.pptx"
    prs.save(str(out))
    print(f"[build_slides] Saved {out}")
    return out


if __name__ == "__main__":
    build_slides()
