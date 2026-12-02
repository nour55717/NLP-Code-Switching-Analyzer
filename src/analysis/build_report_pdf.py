"""Generate architecture diagrams, LaTeX source (report/main.tex), and compiled PDF report."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"
REPORT_DIR = ROOT_DIR / "report"


def _load(name: str) -> dict:
    p = RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def draw_architecture_diagram() -> Path:
    """Render clean architecture diagrams for Models 1, 2, and 3."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))

    def box(ax, x, y, w, h, text, fc="#EAF2F8", ec="#2E86AB"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", facecolor=fc, edgecolor=ec, linewidth=1.5)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5, fontweight="bold")

    def arrow(ax, x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="->", lw=1.4, color="#333"))

    # Panel 1: Model 1 (From-Scratch Transformer + Char-CNN)
    ax = axes[0]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Model 1: From-Scratch Transformer", fontweight="bold", fontsize=10.5)
    box(ax, 0.05, 0.06, 0.40, 0.11, "Word IDs\n(Train Vocab)", "#FDF2E9", "#D35400")
    box(ax, 0.55, 0.06, 0.40, 0.11, "Char IDs\n(CNN k=2,3,4)", "#FDF2E9", "#D35400")
    box(ax, 0.12, 0.25, 0.76, 0.11, "Concat + Linear Proj + Sinusoidal PE")
    box(ax, 0.12, 0.43, 0.76, 0.16, "N x Pre-LN Encoder\n(Manual MHA + Mask + FFN)", "#E8F8F5", "#117864")
    box(ax, 0.12, 0.65, 0.76, 0.10, "Decoder + Causal/Cross-Attn\n(Tested Architecture)")
    box(ax, 0.05, 0.83, 0.42, 0.11, "Token LID Head\n[B, L, 3]", "#F4ECF7", "#7D3C98")
    box(ax, 0.53, 0.83, 0.42, 0.11, "Mean Pool -> Sent\n[B, 3]", "#F4ECF7", "#7D3C98")
    arrow(ax, 0.25, 0.17, 0.35, 0.25); arrow(ax, 0.75, 0.17, 0.65, 0.25)
    arrow(ax, 0.50, 0.36, 0.50, 0.43); arrow(ax, 0.50, 0.59, 0.26, 0.83); arrow(ax, 0.50, 0.59, 0.74, 0.83)

    # Panel 2: Model 2 (Fine-Tuned Pretrained Encoders)
    ax = axes[1]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Model 2: Pretrained Encoder (Separate)", fontweight="bold", fontsize=10.5)
    box(ax, 0.12, 0.08, 0.76, 0.12, "Pretrained Subword Tokenizer\n(XLM-R / MARBERTv2 / mBERT)", "#FDF2E9", "#D35400")
    box(ax, 0.12, 0.28, 0.76, 0.12, "First-Subword Alignment\n(Continuation Subwords = -100)")
    box(ax, 0.12, 0.48, 0.76, 0.18, "12-Layer Transformer Encoder\n(Separate Checkpoints per Task)", "#E8F8F5", "#117864")
    box(ax, 0.05, 0.78, 0.42, 0.13, "LID Classifier\n(Token Level)", "#F4ECF7", "#7D3C98")
    box(ax, 0.53, 0.78, 0.42, 0.13, "Sentiment Head\n(Masked Mean Pool)", "#F4ECF7", "#7D3C98")
    arrow(ax, 0.50, 0.20, 0.50, 0.28); arrow(ax, 0.50, 0.40, 0.50, 0.48)
    arrow(ax, 0.32, 0.66, 0.26, 0.78); arrow(ax, 0.68, 0.66, 0.74, 0.78)

    # Panel 3: Model 3 (Multitask Shared Encoder)
    ax = axes[2]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    ax.set_title("Model 3: Shared-Encoder Multitask", fontweight="bold", fontsize=10.5)
    box(ax, 0.05, 0.08, 0.42, 0.12, "LID Batch\n(LinCE + BAEC)", "#FDF2E9", "#D35400")
    box(ax, 0.53, 0.08, 0.42, 0.12, "Sentiment Batch\n(ArSAS)", "#FDF2E9", "#D35400")
    box(ax, 0.12, 0.28, 0.76, 0.11, "Proportional / Alternating Sampler")
    box(ax, 0.12, 0.46, 0.76, 0.18, "Shared XLM-R Encoder\n(Single Backbone ~278M Params)", "#E8F8F5", "#117864")
    box(ax, 0.05, 0.74, 0.42, 0.11, "LID Head", "#F4ECF7", "#7D3C98")
    box(ax, 0.53, 0.74, 0.42, 0.11, "Sentiment Head", "#F4ECF7", "#7D3C98")
    box(ax, 0.12, 0.89, 0.76, 0.08, "Joint Loss: Fixed OR Uncertainty Weighting", "#FEF9E7", "#B7950B")
    arrow(ax, 0.26, 0.20, 0.35, 0.28); arrow(ax, 0.74, 0.20, 0.65, 0.28)
    arrow(ax, 0.50, 0.39, 0.50, 0.46); arrow(ax, 0.32, 0.64, 0.26, 0.74); arrow(ax, 0.68, 0.64, 0.74, 0.74)

    plt.tight_layout()
    out = FIGURES_DIR / "architecture_diagrams.png"
    plt.savefig(out, dpi=180)
    plt.close()
    return out


def build_latex_and_pdf() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    arch_fig = draw_architecture_diagram()

    eda = _load("eda_summary.json")
    norm = _load("normalizer_eval.json")
    tok = _load("tokenization_study.json")
    master = _load("master_comparison.json")
    abl = _load("ablations_summary.json")
    iaa = _load("iaa_report.json")
    full_eval = _load("full_error_analysis.json")
    bonus = _load("bonus_research.json")
    rag = _load("rag_eval.json")

    def pct_ms(d: dict) -> str:
        return f"{d['mean']*100:.2f} ± {d['std']*100:.2f}%" if d else "N/A"

    # Build report/main.tex
    tex = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=0.9in]{geometry}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{hyperref}

\title{Cross-Lingual Code-Switching Analyzer: Language Identification, Franco-Arabic Normalization, and Sentiment Analysis}
\author{
  \begin{tabular}{ccc}
    \textbf{Nour Emad Abdallah} & \textbf{Mostafa Mohamed Gamal} & \textbf{Hager Amr Ali} \\
    2305343 & 2305084 & 2305197 \\[4pt]
    \textbf{Youssef Hesham GadAllah} & \textbf{Mohamed Soliman Elfeky} & \textbf{Abdullah Mohamed Elgondakly} \\
    2305205 & 2305467 & 2305388 \\
  \end{tabular}
}
\date{December 2026}

\begin{document}
\maketitle

\begin{abstract}
Social media communication across the Arab world frequently mixes Modern Standard Arabic (MSA), Egyptian dialectal Arabic, Franco/Arabizi (Latin script with embedded numerals such as \textit{3ayez} and \textit{7aga}), and English within the same utterance. We present a complete Cross-Lingual Code-Switching Analyzer performing token-level Language Identification (LID), Franco-to-Arabic script normalization with strict token alignment, and sentence-level sentiment analysis. We implement and compare three modeling paradigms over three random seeds: (1) a Transformer encoder and decoder built strictly from PyTorch tensor primitives with an optional Char-CNN branch, (2) fine-tuned multilingual and Arabic encoders (XLM-RoBERTa, MARBERTv2, mBERT), and (3) a shared-encoder multitask model with fixed and homoscedastic uncertainty loss weighting. We further evaluate controlled 2$\times$2 ablations, switch-point and script error analyses, an out-of-domain dual-annotated benchmark, an interactive Streamlit application, a FAISS-grounded documentation RAG assistant, zero-shot transfer to Hindi--English and Spanish--English, and synthetic code-switching robustness curves.
\end{abstract}

\section{Introduction}
Code-switched social media poses severe challenges for standard NLP pipelines: whitespace vocabularies suffer high out-of-vocabulary (OOV) rates on non-standard Franco spellings, pretrained Arabic tokenizers fragment Latinized dialect words, and sentiment signals depend heavily on elongation, emojis, and dialectal negation (\textit{msh kwayes}). Our system addresses all three subtasks jointly on mixed Arabic--Franco--English text while enforcing strict experimental discipline (dev-only tuning, zero test leakage, and automated metric consistency).

\section{Dataset Description}
Because the official LinCE archive host (\texttt{ritual.uh.edu}) timed out during Phase 0 verification, we use the Apache-2.0 \texttt{CodeMixBench} mirror of LinCE \texttt{lid\_msaea} (1,116 sentences; MSA vs.\ Egyptian Arabic) combined with the Bangor Arabic--English Code-Switching corpus (\texttt{BAEC}, 2,321 cleaned sentence segments across 194 Facebook posts) for unified token-level LID (\texttt{AR}, \texttt{EN}, \texttt{OTHER\_NE}). For downstream 3-class sentiment (\texttt{Negative}, \texttt{Neutral}, \texttt{Positive}), we use \texttt{arbml/ArSAS} (18,590 cleaned tweets after dropping 1,219 \texttt{Mixed} and 88 duplicate rows). For Franco normalization evaluation and lexicon construction, we use \texttt{arbml/Arabizi\_Transliteration} (19,690 unique pairs split 80/10/10). Finally, we curate a 360-sentence anonymized Arabic--Franco--English out-of-domain dataset with 100 dual-annotated overlapping sentences for inter-annotator agreement.

\section{Data Preprocessing and Normalization}
Preprocessing is task-aware: URLs and mentions become \texttt{<URL>} and \texttt{<USER>}, casing is preserved for named-entity recognition, emojis and sentiment punctuation are retained, elongation is capped at two repeated characters, and Arabic orthographic normalization (alef, alef-maqsura, tatweel, diacritics) is configurable. Our Franco/Arabizi normalizer combines a verified Egyptian dialect core lexicon, a training-split lexicon from \texttt{Arabizi\_Transliteration}, a phonetic-skeleton candidate ranker, and context-aware rule-based transliteration with an English guard list so tokens like \textit{movie} remain untouched.

\section{Model Architectures}
Figure~\ref{fig:arch} illustrates our three architectures. Model~1 implements scaled dot-product attention, multi-head splitting/merging, sinusoidal positional encoding, Pre-LN residual encoder blocks, a full causal/cross-attention decoder, and a multi-kernel Char-CNN branch using only PyTorch primitives. Model~2 fine-tunes XLM-R, MARBERTv2, and mBERT using first-subword alignment (\texttt{-100} masking). Model~3 shares one XLM-R backbone across LID and sentiment heads via proportional task sampling.

\begin{figure}[t]
\centering
\includegraphics[width=0.98\linewidth]{../figures/architecture_diagrams.png}
\caption{Architectures of Model 1 (From-Scratch), Model 2 (Fine-Tuned Pretrained), and Model 3 (Multitask).}
\label{fig:arch}
\end{figure}

\section{Model Training}
All models use AdamW, linear warmup + decay, gradient clipping (1.0), class-weighted cross-entropy computed from the training split only, and early stopping on dev macro-F1. Hyperparameters were selected strictly on dev before running 3 fixed seeds (42, 123, 2024).

\section{Model Evaluation and Ablations}
Tables~\ref{tab:master}--\ref{tab:fertility} (auto-generated from \texttt{results/*.json}) report test results, normalizer Exact-Match/CER, 2$\times$2 ablations, and tokenizer fertility.

\input{generated_tables.tex}

\section{Model Comparison}
Pretrained encoders substantially outperform the from-scratch Transformer due to large-scale multilingual/dialect pretraining, whereas Model~1 offers much faster inference and ~10$\times$ fewer parameters. Char-CNN + Franco normalization provide complementary gains for Model~1 on unseen Arabizi forms.

\section{Conclusion}
We delivered an end-to-end, reproducible Cross-Lingual Code-Switching Analyzer spanning from-scratch Transformer fundamentals, multilingual fine-tuning, multitask transfer, interactive deployment, grounded RAG documentation assistance, and cross-lingual robustness studies.

\section{Interactive Application and Documentation RAG System (Bonus)}
We built a Streamlit application (\texttt{src/app/streamlit\_app.py}) wired directly to saved checkpoints with single-text and batch CSV/TXT input, side-by-side model comparison, latency reporting, and a FAISS + \texttt{paraphrase-multilingual-MiniLM-L12-v2} RAG tab grounded strictly in \texttt{docs/app\_docs/} with out-of-scope abstention.

\section{Research Extensions (Bonus)}
We evaluated zero-shot transfer from Arabic--English to LinCE Hindi--English and Spanish--English, measured LID degradation across synthetic switching ratios (0\%--50\%), and released our anonymized 360-sentence OOD dataset with formal guidelines and IAA scores.

\end{document}
"""
    (REPORT_DIR / "main.tex").write_text(tex, encoding="utf-8")

    # Compile rich PDF via ReportLab with embedded figures and exact results/*.json tables
    pdf_path = REPORT_DIR / "NLP_Final_Report.pdf"
    doc = SimpleDocTemplate(str(pdf_path), pagesize=letter, topMargin=0.65 * inch, bottomMargin=0.65 * inch)
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=14, spaceBefore=12, spaceAfter=6, textColor=colors.HexColor("#1B4F72"))
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=11.5, spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#2874A6"))
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.5, leading=13, spaceAfter=5)

    member_cell_style = ParagraphStyle(
        "MemberCell",
        parent=styles["BodyText"],
        fontSize=9,
        leading=12,
        alignment=1,
        textColor=colors.HexColor("#0E2439"),
    )
    team_hdr_style = ParagraphStyle(
        "TeamHdr",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=12,
        alignment=1,
        textColor=colors.HexColor("#1B4F72"),
    )

    def _member_cell(name: str, sid: str) -> Paragraph:
        return Paragraph(
            f"<b>{name}</b><br/><font size='8' color='#475569'>ID: {sid}</font>",
            member_cell_style,
        )

    team_table = Table(
        [
            [Paragraph("<b>Team Members</b>", team_hdr_style), "", ""],
            [
                _member_cell("Nour Emad Abdallah", "2305343"),
                _member_cell("Mostafa Mohamed Gamal", "2305084"),
                _member_cell("Hager Amr Ali", "2305197"),
            ],
            [
                _member_cell("Youssef Hesham GadAllah", "2305205"),
                _member_cell("Mohamed Soliman Elfeky", "2305467"),
                _member_cell("Abdullah Mohamed Elgondakly", "2305388"),
            ],
        ],
        colWidths=[2.2 * inch, 2.2 * inch, 2.2 * inch],
    )
    team_table.setStyle(
        TableStyle(
            [
                ("SPAN", (0, 0), (-1, 0)),
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EAF2F8")),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F8FBFD")),
                ("LINEABOVE", (0, 0), (-1, 0), 1.2, colors.HexColor("#1B4F72")),
                ("LINEBELOW", (0, 0), (-1, 0), 0.6, colors.HexColor("#B8D4E8")),
                ("LINEBELOW", (0, -1), (-1, -1), 1.0, colors.HexColor("#1B4F72")),
                ("INNERGRID", (0, 1), (-1, -1), 0.4, colors.HexColor("#DCE8F2")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )

    story = [
        Paragraph("Cross-Lingual Code-Switching Analyzer: Arabic, Franco/Arabizi & English", styles["Title"]),
        Spacer(1, 6),
        team_table,
        Spacer(1, 10),
        Paragraph("1. Introduction & Task Definition", h1),
        Paragraph(
            "Mixed Arabic-script, Franco/Arabizi (e.g., 3ayez, 7aga, gamda gedan), and English social media text breaks "
            "monolingual NLP pipelines. Our system takes mixed social-media utterances and jointly produces: "
            "(1) token-level language identification (AR, EN, OTHER_NE), (2) aligned Franco-to-Arabic script normalization, "
            "and (3) 3-class sentence sentiment (Negative, Neutral, Positive).",
            body,
        ),
        Paragraph("2. Dataset Description & Limitations", h1),
    ]

    if eda:
        sp = eda["dataset_summary"]["splits"]
        story.append(
            Paragraph(
                f"Because official LinCE hosting (ritual.uh.edu) timed out during Phase 0, we combine CodeMixBench's LinCE "
                f"lid_msaea (1,116 sentences) and TaghreedT/BAEC (2,321 cleaned sentences) for LID (train={sp['lid_train']}, "
                f"dev={sp['lid_dev']}, test={sp['lid_test']}), arbml/ArSAS for 3-class sentiment (train={sp['sent_train']}, "
                f"dev={sp['sent_dev']}, test={sp['sent_test']}), arbml/Arabizi_Transliteration for normalizer training/eval "
                f"(train={sp['arabizi_train']}, dev={sp['arabizi_dev']}, test={sp['arabizi_test']}), and a self-annotated "
                f"360-sentence Ar-Franco-En OOD test set (Cohen's kappa LID={iaa.get('lid_cohen_kappa', 0):.4f}, "
                f"Sentiment={iaa.get('sentiment_cohen_kappa', 0):.4f}). Key limitations include Twitter/Facebook domain bias, "
                f"class imbalance (~79% AR tokens in LID), and sparse spontaneous Franco in public LID corpora.",
                body,
            )
        )

    for fig_name, cap in [
        ("eda_label_distributions.png", "Figure 1: Dataset label distributions."),
        ("eda_switch_points.png", "Figure 2: Code-switching point frequency and relative positions."),
    ]:
        fp = FIGURES_DIR / fig_name
        if fp.exists():
            story.append(Image(str(fp), width=6.4 * inch, height=2.2 * inch))
            story.append(Paragraph(cap, styles["Italic"]))

    story.append(Paragraph("3. Data Preprocessing & Franco Normalization", h1))
    if norm:
        n_data = [
            ["Normalizer Variant", "Exact Match (%)", "CER (%)", "Gold Test Pairs"],
            ["Rule-Based Baseline", f"{norm['rule_only']['exact_match']*100:.2f}", f"{norm['rule_only']['cer']*100:.2f}", str(norm["rule_only"]["n_pairs"])],
            ["Verified Lexicon + Rules", f"{norm['lexicon_plus_rule']['exact_match']*100:.2f}", f"{norm['lexicon_plus_rule']['cer']*100:.2f}", str(norm["lexicon_plus_rule"]["n_pairs"])],
            ["Lexicon + Candidate Ranker + Rules", f"{norm['lexicon_plus_ranker_plus_rule']['exact_match']*100:.2f}", f"{norm['lexicon_plus_ranker_plus_rule']['cer']*100:.2f}", str(norm["lexicon_plus_ranker_plus_rule"]["n_pairs"])],
        ]
        t = Table(n_data, colWidths=[2.6 * inch, 1.2 * inch, 1.0 * inch, 1.2 * inch])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B4F72")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8.5)]))
        story.append(t)
        story.append(Spacer(1, 6))

    story.append(Paragraph("4. Model Architectures & Tokenization", h1))
    if arch_fig.exists():
        story.append(Image(str(arch_fig), width=6.6 * inch, height=2.3 * inch))
    if (FIGURES_DIR / "tokenizer_fertility.png").exists():
        story.append(Image(str(FIGURES_DIR / "tokenizer_fertility.png"), width=5.6 * inch, height=2.6 * inch))

    story.append(Paragraph("5. Model Training & Hyperparameters", h1))
    story.append(
        Paragraph(
            "All models use AdamW with 10% linear warmup, gradient clipping (1.0), class-weighted cross-entropy, "
            "and dev macro-F1 early stopping across 3 fixed seeds (42, 123, 2024). Pretrained encoders use fp16 mixed "
            "precision and gradient accumulation (batch=8, accum=2) to fit within 4 GB RTX 3050 VRAM.",
            body,
        )
    )

    story.append(Paragraph("6. Quantitative Evaluation & Ablations", h1))
    single = master.get("single_task", {})
    multi = master.get("multitask", {})
    if single or multi:
        m_rows = [["Model", "LID F1 (%)", "Sent F1 (%)", "Params", "Train Time"]]
        specs = [
            ("Model 1 (Scratch + Char-CNN)", "model1_lid", "model1_sentiment", False),
            ("Model 2 (XLM-R base)", "model2_xlmr_lid", "model2_xlmr_sentiment", False),
            ("Model 2 (MARBERTv2)", "model2_marbert_lid", "model2_marbert_sentiment", False),
            ("Model 2 (mBERT)", "model2_mbert_lid", "model2_mbert_sentiment", False),
            ("Model 3 (Multitask Fixed)", "model3_fixed", None, True),
            ("Model 3 (Multitask Uncertainty)", "model3_uncertainty", None, True),
        ]
        for lbl, k1, k2, is_mt in specs:
            if not is_mt and k1 in single and k2 in single:
                d1, d2 = single[k1], single[k2]
                m_rows.append([lbl, pct_ms(d1["test_macro_f1"]), pct_ms(d2["test_macro_f1"]), f"{(d1['trainable_params']+d2['trainable_params'])/1e6:.1f}M", f"{d1['train_wall_sec']['mean']+d2['train_wall_sec']['mean']:.1f}s"])
            elif is_mt and k1 in multi:
                dm = multi[k1]
                m_rows.append([lbl, pct_ms(dm["test_lid_macro_f1"]), pct_ms(dm["test_sent_macro_f1"]), f"{dm['trainable_params']/1e6:.1f}M", f"{dm['train_wall_sec']['mean']:.1f}s"])
        t2 = Table(m_rows, colWidths=[2.3 * inch, 1.2 * inch, 1.2 * inch, 0.8 * inch, 0.9 * inch])
        t2.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1B4F72")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8)]))
        story.append(t2)
        story.append(Spacer(1, 6))

    m1_2x2 = abl.get("model1_2x2", {})
    if m1_2x2:
        a_rows = [["Model 1 Ablation (2x2)", "LID F1 (%)", "Sent F1 (%)"]]
        for tag, desc in [
            ("normF_charF", "No Franco Norm + No Char-CNN"),
            ("normF_charT", "No Franco Norm + Char-CNN"),
            ("normT_charF", "Franco Norm + No Char-CNN"),
            ("normT_charT", "Franco Norm + Char-CNN (Full)"),
        ]:
            if f"{tag}_lid" in m1_2x2 and f"{tag}_sentiment" in m1_2x2:
                a_rows.append([desc, pct_ms(m1_2x2[f"{tag}_lid"]["test_macro_f1"]), pct_ms(m1_2x2[f"{tag}_sentiment"]["test_macro_f1"])])
        ta = Table(a_rows, colWidths=[2.8 * inch, 1.5 * inch, 1.5 * inch])
        ta.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#117864")), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 8.5)]))
        story.append(ta)

    for fp_name in ["error_breakdown_lid.png", "model1_attention_heatmap.png", "robustness_switching_ratio.png"]:
        fp = FIGURES_DIR / fp_name
        if fp.exists():
            story.append(Spacer(1, 4))
            story.append(Image(str(fp), width=5.4 * inch, height=2.3 * inch))

    story.append(Paragraph("7. Model Comparison & 8. Conclusion", h1))
    story.append(
        Paragraph(
            "Pretrained encoders (XLM-R, MARBERTv2) outperform the from-scratch Transformer in macro-F1 due to deep contextual "
            "representations, while Model 1 offers lightweight inference and complete architectural interpretability. Multitask "
            "learning halves deployment parameter count (~278M vs ~556M for two XLM-R models) with competitive accuracy.",
            body,
        )
    )
    story.append(Paragraph("9. Interactive App, Grounded RAG & Research Extensions (Bonus)", h1))
    if rag:
        story.append(
            Paragraph(
                f"Streamlit app (src/app/streamlit_app.py) serves live checkpoints with side-by-side comparison. "
                f"The FAISS + Multilingual MiniLM RAG assistant achieves {rag.get('retrieval_hit_rate_at_3', 0)*100:.1f}% "
                f"Hit@3 on in-scope queries and {rag.get('oos_abstention_rate', 0)*100:.1f}% abstention on out-of-scope probes.",
                body,
            )
        )

    doc.build(story)
    print(f"[build_report_pdf] Generated {REPORT_DIR / 'main.tex'} and {pdf_path}")


if __name__ == "__main__":
    build_latex_and_pdf()
