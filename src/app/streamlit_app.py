"""Interactive Streamlit Application & NLP Reference Hub.

Styled in the clean, bright, multi-column quick-reference aesthetic inspired by
Streamlit's Snowflake Cheat Sheet (`syasini/snowflake_cheatsheet`), wired to our
real saved model checkpoints, Arabizi normalizer, empirical benchmark results,
saved project figures, and offline Documentation RAG assistant.
"""

from __future__ import annotations

import gc
import html
import io
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import streamlit as st
import torch
from src.utils.hf_env import configure_hf_cache

configure_hf_cache(offline=True)
from transformers import AutoTokenizer

from src.data.datasets import LID_ID2LABEL, LID_LABELS, PROCESSED_DIR, SENT_ID2LABEL, SENT_LABELS
from src.models.finetune_encoder import PretrainedTaskModel, decode_subword_preds_to_words
from src.models.multitask import MultitaskEncoderModel
from src.models.scratch_transformer import ScratchTransformerModel
from src.normalization.arabizi import ArabiziNormalizer
from src.preprocessing.cleaner import PreprocessConfig, preprocess_tokens, simple_social_tokenize
from src.rag.pipeline import DocumentationRAG
from src.tokenization.word_char import CharVocab, WordVocab, batch_encode_scratch
from src.training.trainer import CHECKPOINTS_DIR, get_device

ROOT_DIR = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT_DIR / "results"
FIGURES_DIR = ROOT_DIR / "figures"

TAG_COLORS: Dict[str, str] = {
    "AR": "#11567F",       # Deep Navy
    "EN": "#0284C7",       # Ice Blue
    "OTHER_NE": "#64748B", # Slate Gray
}

SENTIMENT_COLORS: Dict[str, str] = {
    "Positive": "#059669",
    "Neutral": "#D97706",
    "Negative": "#DC2626",
}

MODEL_OPTIONS: Dict[str, str] = {
    "Model 2 · Fine-Tuned MARBERTv2": "model2_marbert",
    "Model 2 · Fine-Tuned XLM-RoBERTa": "model2_xlmr",
    "Model 2 · Fine-Tuned mBERT": "model2_mbert",
    "Model 3 · Multitask XLM-R (Fixed)": "model3_fixed",
    "Model 3 · Multitask XLM-R (Uncertainty)": "model3_uncertainty",
    "Model 1 · From-Scratch Transformer": "model1",
}

PRESET_EXAMPLES: List[str] = [
    "el movie كانت gamda gedaaaan",
    "el service fe Cairo was msh kwayes khales",
    "ana 3ayez check el schedule bokra on Zoom",
    "الفيلم ده ممتاز literally 10/10",
]

GALLERY_FIGURES: List[tuple[str, str]] = [
    ("Model Architectures Overview", "architecture_diagrams.png"),
    ("EDA: Label Distributions", "eda_label_distributions.png"),
    ("EDA: Sentence Lengths & Scripts", "eda_lengths_and_scripts.png"),
    ("EDA: Code-Switch Points", "eda_switch_points.png"),
    ("Tokenizer Fertility (AR vs EN vs Franco)", "tokenizer_fertility.png"),
    ("Model 1 Attention Heatmap", "model1_attention_heatmap.png"),
    ("LID Error Breakdown", "error_breakdown_lid.png"),
    ("Robustness vs Code-Switching Ratio", "robustness_switching_ratio.png"),
]


def inject_clean_css() -> None:
    """Apply clean, airy Snowflake-inspired light styling over native Streamlit components."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1380px;
        }
        .cs-hero {
            background: linear-gradient(125deg, #0E2439 0%, #11567F 58%, #29B5E8 100%);
            color: #FFFFFF;
            padding: 1.4rem 1.85rem;
            border-radius: 12px;
            margin-bottom: 1.25rem;
            box-shadow: 0 4px 16px rgba(17, 86, 127, 0.14);
        }
        .cs-eyebrow {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.12em;
            text-transform: uppercase;
            color: #BAE6FD;
            margin-bottom: 0.3rem;
        }
        .cs-hero h1 {
            margin: 0 0 0.32rem 0;
            font-size: 1.82rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #FFFFFF;
        }
        .cs-hero p {
            margin: 0 0 0.8rem 0;
            font-size: 0.96rem;
            color: #E0F2FE;
        }
        .cs-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.16);
            border: 1px solid rgba(255, 255, 255, 0.30);
            color: #FFFFFF;
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.18rem 0.65rem;
            border-radius: 999px;
            margin-right: 0.45rem;
        }
        .cs-sec-hdr {
            background: #EFF8FD;
            border-left: 4px solid #29B5E8;
            color: #0E2439;
            padding: 0.48rem 0.85rem;
            border-radius: 0 6px 6px 0;
            font-weight: 700;
            font-size: 0.96rem;
            margin: 0.2rem 0 0.8rem 0;
        }
        .cs-tip {
            background: #F4FAFE;
            border: 1px solid #CBE7F7;
            border-left: 4px solid #11567F;
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            font-size: 0.86rem;
            line-height: 1.5;
            color: #0E2439;
            margin: 0.5rem 0;
        }
        .cs-side-card {
            background: #FFFFFF;
            border: 1px solid #D7E9F5;
            border-radius: 8px;
            padding: 0.68rem 0.8rem;
            margin-bottom: 0.7rem;
            font-size: 0.84rem;
            line-height: 1.65;
            color: #0E2439;
        }
        .cs-pill-row {
            margin-top: 0.25rem;
        }
        .cs-sent-pill {
            display: inline-block;
            padding: 0.16rem 0.62rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 600;
        }
        div[data-testid="stExpander"] details {
            border: 1px solid #DCEAF4;
            border-radius: 8px;
            background-color: #FFFFFF;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.4rem;
            border-bottom: 2px solid #E2EEF6;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 0.48rem 1.05rem;
            font-weight: 600;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_normalizer() -> ArabiziNormalizer:
    return ArabiziNormalizer.from_lexicon_file(PROCESSED_DIR / "arabizi_lexicon.json")


@st.cache_resource
def load_rag() -> DocumentationRAG:
    return DocumentationRAG()


@st.cache_data
def load_json_safe(filename: str) -> Optional[dict]:
    path = RESULTS_DIR / filename
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


_ACTIVE_CACHE_KEY: Dict[str, Optional[str]] = {"key": None}


def get_model_bundle(model_key: str) -> Optional[dict]:
    """Return cached model bundle, evicting the previous model first to keep RAM bounded."""
    if _ACTIVE_CACHE_KEY["key"] is not None and _ACTIVE_CACHE_KEY["key"] != model_key:
        load_model_bundle.clear()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    _ACTIVE_CACHE_KEY["key"] = model_key
    return load_model_bundle(model_key)


@st.cache_resource(max_entries=1)
def load_model_bundle(model_key: str) -> Optional[dict]:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    device = get_device()
    if model_key == "model1":
        lid_dir = CHECKPOINTS_DIR / "model1_lid_seed42"
        sent_dir = CHECKPOINTS_DIR / "model1_sentiment_seed42"
        if not (lid_dir / "best.pt").exists():
            lid_dir = CHECKPOINTS_DIR / "smoke_model1_lid_seed42"
            sent_dir = CHECKPOINTS_DIR / "smoke_model1_sentiment_seed42"
        if not (lid_dir / "best.pt").exists() or not (sent_dir / "best.pt").exists():
            return None

        def build_m1(cdir: Path):
            ckpt = torch.load(cdir / "best.pt", map_location=device, weights_only=True)
            cfg = ckpt["config"]
            wv = WordVocab.load(cdir / "word_vocab.json")
            cv_p = cdir / "char_vocab.json"
            cv = CharVocab.load(cv_p) if cv_p.exists() and cfg["use_char_features"] else None
            m = ScratchTransformerModel(
                vocab_size=cfg["vocab_size"],
                num_lid_labels=len(LID_LABELS),
                num_sent_labels=len(SENT_LABELS),
                d_model=cfg["d_model"],
                n_heads=cfg["n_heads"],
                n_layers=cfg["n_layers"],
                d_ff=cfg["d_ff"],
                dropout=0.0,
                max_len=cfg["max_len"],
                norm_first=cfg["norm_first"],
                pos_encoding=cfg["pos_encoding"],
                use_char_features=cfg["use_char_features"],
                char_vocab_size=cfg["char_vocab_size"],
            ).to(device)
            m.load_state_dict(ckpt["state_dict"])
            m.eval()
            return m, cfg, wv, cv

        return {"kind": "scratch", "lid": build_m1(lid_dir), "sent": build_m1(sent_dir), "device": device}

    if model_key in {"model2_xlmr", "model2_marbert", "model2_mbert"}:
        lid_dir = CHECKPOINTS_DIR / f"{model_key}_lid_seed42"
        sent_dir = CHECKPOINTS_DIR / f"{model_key}_sentiment_seed42"
        if not (lid_dir / "best.pt").exists() or not (sent_dir / "best.pt").exists():
            return None
        ck_l = torch.load(lid_dir / "best.pt", map_location=device, weights_only=True)
        tok = AutoTokenizer.from_pretrained(ck_l["model_name"])
        m_l = PretrainedTaskModel(ck_l["model_name"], "lid", len(LID_LABELS), dropout=0.0).to(device)
        m_l.load_state_dict(ck_l["state_dict"])
        m_l.eval()
        max_len = ck_l.get("max_len", 128)
        del ck_l
        gc.collect()

        ck_s = torch.load(sent_dir / "best.pt", map_location=device, weights_only=True)
        m_s = PretrainedTaskModel(ck_s["model_name"], "sentiment", len(SENT_LABELS), dropout=0.0).to(device)
        m_s.load_state_dict(ck_s["state_dict"])
        m_s.eval()
        del ck_s
        gc.collect()
        return {"kind": "pretrained", "tok": tok, "lid": m_l, "sent": m_s, "max_len": max_len, "device": device}

    if model_key in {"model3_fixed", "model3_uncertainty"}:
        cdir = CHECKPOINTS_DIR / f"{model_key}_seed42"
        if not (cdir / "best.pt").exists():
            return None
        ck = torch.load(cdir / "best.pt", map_location=device, weights_only=True)
        tok = AutoTokenizer.from_pretrained(ck["model_name"])
        default_w = "uncertainty" if "uncertainty" in model_key else "fixed"
        m = MultitaskEncoderModel(
            ck["model_name"], len(LID_LABELS), len(SENT_LABELS), dropout=0.0, loss_weighting=ck.get("loss_weighting", default_w)
        ).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        max_len = ck.get("max_len", 128)
        del ck
        gc.collect()
        return {"kind": "multitask", "tok": tok, "model": m, "max_len": max_len, "device": device}

    return None


def predict_single(
    text: str, model_key: str, normalizer: ArabiziNormalizer, use_normalizer: bool = True
) -> Dict[str, object]:
    raw_tokens = simple_social_tokenize(text)
    if not raw_tokens:
        raise ValueError("Input text produced zero tokens. Please enter at least one word.")

    prep_tokens = preprocess_tokens(raw_tokens, PreprocessConfig())
    if use_normalizer:
        norm_tokens, norm_infos = normalizer.normalize_tokens(prep_tokens)
        norm_sources = [info.source for info in norm_infos]
    else:
        norm_tokens = list(prep_tokens)
        norm_sources = ["raw"] * len(prep_tokens)

    bundle = get_model_bundle(model_key)
    if bundle is None:
        raise FileNotFoundError(
            f"Checkpoint for '{model_key}' not found under checkpoints/. Run `make train_all` (or `make smoke` for Model 1)."
        )

    device = bundle["device"]
    t0 = time.perf_counter()

    if bundle["kind"] == "scratch":
        m_l, cfg_l, wv_l, cv_l = bundle["lid"]
        m_s, cfg_s, wv_s, cv_s = bundle["sent"]
        ids_l, mask_l, cids_l = batch_encode_scratch(
            [norm_tokens], wv_l, cfg_l["max_len"] - 8, cv_l, cfg_l.get("max_char_len", 16)
        )
        ids_s, mask_s, cids_s = batch_encode_scratch(
            [norm_tokens], wv_s, cfg_s["max_len"] - 8, cv_s, cfg_s.get("max_char_len", 16)
        )
        with torch.no_grad():
            l_logits = m_l.forward_lid(ids_l.to(device), mask_l.to(device), cids_l.to(device) if cids_l is not None else None)
            s_logits = m_s.forward_sentiment(ids_s.to(device), mask_s.to(device), cids_s.to(device) if cids_s is not None else None)
        p_ids = l_logits[0].argmax(dim=-1).cpu().tolist()[: len(raw_tokens)]
        lid_tags = [LID_ID2LABEL[p] for p in p_ids]
        if len(lid_tags) < len(raw_tokens):
            lid_tags.extend(["OTHER_NE"] * (len(raw_tokens) - len(lid_tags)))
        s_probs = torch.softmax(s_logits[0], dim=-1).cpu().tolist()
    else:
        tok = bundle["tok"]
        enc = tok([norm_tokens], is_split_into_words=True, padding=True, truncation=True, max_length=bundle["max_len"], return_tensors="pt")
        ids = enc["input_ids"].to(device)
        mask = enc["attention_mask"].to(device)
        with torch.no_grad():
            if bundle["kind"] == "pretrained":
                l_logits = bundle["lid"](ids, mask)
                s_logits = bundle["sent"](ids, mask)
            else:
                l_logits, s_logits = bundle["model"](ids, mask)
        sub_p = l_logits[0].argmax(dim=-1).cpu().tolist()
        w_p = decode_subword_preds_to_words(sub_p, enc.word_ids(batch_index=0), len(raw_tokens), 0)
        lid_tags = [LID_ID2LABEL[p] for p in w_p]
        s_probs = torch.softmax(s_logits[0], dim=-1).cpu().tolist()

    latency_ms = (time.perf_counter() - t0) * 1000.0
    best_s = int(max(range(len(s_probs)), key=lambda i: s_probs[i]))
    switches = sum(1 for a, b in zip(lid_tags, lid_tags[1:]) if a != b)
    return {
        "raw_tokens": raw_tokens,
        "norm_tokens": norm_tokens,
        "norm_text": " ".join(norm_tokens),
        "lid_tags": lid_tags,
        "switch_points": switches,
        "sentiment": SENT_ID2LABEL[best_s],
        "confidence": float(s_probs[best_s]),
        "probs": {SENT_ID2LABEL[i]: float(s_probs[i]) for i in range(len(SENT_LABELS))},
        "latency_ms": latency_ms,
        "norm_sources": norm_sources,
    }


def render_colored_tokens(tokens: List[str], tags: List[str], norm_tokens: List[str]) -> str:
    spans = []
    for tok, tag, ntok in zip(tokens, tags, norm_tokens):
        color = TAG_COLORS.get(tag, "#64748B")
        sub = f" → {html.escape(ntok)}" if ntok != tok else ""
        spans.append(
            f"<span style='display:inline-block;margin:3px 5px 3px 0;padding:4px 10px;border-radius:7px;"
            f"background:{color}16;border:1px solid {color}70;font-size:14px;'>"
            f"<b style='color:#0E2439;'>{html.escape(tok)}</b>"
            f"<span style='color:#475569;font-size:12px;'>{sub}</span> "
            f"<sup style='color:{color};font-weight:700;font-size:10.5px;'>{tag}</sup></span>"
        )
    return "<div style='line-height:2.3;padding:0.2rem 0;'>" + "".join(spans) + "</div>"


def render_sidebar() -> tuple[str, List[str], bool]:
    """Build the persistent Snowflake-style sidebar with model controls and quick legend."""
    with st.sidebar:
        st.markdown("### CSW Research Hub")
        st.caption("Arabic · Franco/Arabizi · English Code-Switching Analyzer")
        st.divider()

        st.markdown("**Model & Pipeline**")
        selected_label = st.selectbox("Primary Model", list(MODEL_OPTIONS.keys()), index=0)
        compare_all = st.checkbox("Compare models side-by-side", value=True)
        compare_labels: List[str] = []
        if compare_all:
            compare_labels = st.multiselect(
                "Comparison Models",
                list(MODEL_OPTIONS.keys()),
                default=[
                    "Model 2 · Fine-Tuned MARBERTv2",
                    "Model 3 · Multitask XLM-R (Fixed)",
                    "Model 1 · From-Scratch Transformer",
                ],
                help="Select 2–3 models to compare while keeping CPU/RAM usage bounded.",
            )
        use_normalizer = st.checkbox("Enable Franco -> Arabic Normalizer", value=True)

        st.divider()
        st.markdown("**Tag Legend**")
        st.markdown(
            f"""
            <div class="cs-side-card">
              <div><span style="color:{TAG_COLORS['AR']};font-weight:700;">AR</span> — Arabic script &amp; Arabizi</div>
              <div><span style="color:{TAG_COLORS['EN']};font-weight:700;">EN</span> — English tokens</div>
              <div><span style="color:{TAG_COLORS['OTHER_NE']};font-weight:700;">OTHER_NE</span> — Punctuation, URLs, NEs</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("**Arabizi Numerals Map**")
        st.code("3->ع  7->ح  5->خ  2->ء\n8->غ  9->ق  6->ط  4->ش\nsh->ش kh->خ gh->غ th->ث", language="text")

        st.markdown(
            """
            <div class="cs-tip">
              <b>Benchmark Note:</b> <b>MARBERTv2</b> leads all single-task encoders on
              LID (<code>0.936</code> F1) and Sentiment (<code>0.839</code> F1) across 3 seeds.
            </div>
            """,
            unsafe_allow_html=True,
        )
    return selected_label, compare_labels, use_normalizer


def render_analyzer_tab(
    normalizer: ArabiziNormalizer,
    selected_label: str,
    compare_labels: List[str],
    use_normalizer: bool,
) -> None:
    """Tab 1: Two-column interactive code-switching studio and model comparator."""
    col_in, col_preview = st.columns([1.45, 1.0], gap="medium")

    with col_in:
        with st.container(border=True):
            st.markdown('<div class="cs-sec-hdr">Interactive Input</div>', unsafe_allow_html=True)
            example = st.selectbox("Sample Presets", PRESET_EXAMPLES)
            user_text = st.text_area(
                "Enter mixed Arabic / Franco / English social-media text:",
                value=example,
                height=96,
            )
            btn_col, badge_col = st.columns([1, 2])
            run_clicked = btn_col.button("Analyze Text", type="primary", width="stretch")
            badge_col.caption(
                f"Active model: **{selected_label}** | Normalizer: **{'ON' if use_normalizer else 'OFF'}**"
            )

    with col_preview:
        with st.container(border=True):
            st.markdown('<div class="cs-sec-hdr">Batch & Token Preview</div>', unsafe_allow_html=True)
            live_tokens = simple_social_tokenize(user_text)
            changed = 0
            if live_tokens and use_normalizer:
                norm_preview, _ = normalizer.normalize_tokens(preprocess_tokens(live_tokens, PreprocessConfig()))
                changed = sum(1 for a, b in zip(live_tokens, norm_preview) if a != b)
            p1, p2 = st.columns(2)
            p1.metric("Input Tokens", len(live_tokens))
            p2.metric("Normalized Words", changed)
            uploaded = st.file_uploader("Batch Upload (.txt or .csv)", type=["txt", "csv"])

    if run_clicked:
        try:
            m_key = MODEL_OPTIONS[selected_label]
            res = predict_single(user_text, m_key, normalizer, use_normalizer=use_normalizer)

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Predicted Sentiment", str(res["sentiment"]), border=True)
            k2.metric("Confidence", f"{res['confidence']:.1%}", border=True)
            k3.metric("Latency", f"{res['latency_ms']:.1f} ms", border=True)
            k4.metric("Code-Switch Points", int(res["switch_points"]), border=True)

            out_left, out_right = st.columns([1.5, 1.0], gap="medium")
            with out_left:
                with st.container(border=True):
                    st.markdown('<div class="cs-sec-hdr">Token-Level LID & Franco Normalization</div>', unsafe_allow_html=True)
                    st.markdown(
                        render_colored_tokens(res["raw_tokens"], res["lid_tags"], res["norm_tokens"]),
                        unsafe_allow_html=True,
                    )
                    st.info(f"**Normalized Text:** `{res['norm_text']}`")

            with out_right:
                with st.container(border=True):
                    st.markdown('<div class="cs-sec-hdr">Sentiment Class Probabilities</div>', unsafe_allow_html=True)
                    probs_df = pd.DataFrame(
                        {"Class": list(res["probs"].keys()), "Probability": list(res["probs"].values())}
                    ).set_index("Class")
                    st.bar_chart(probs_df, height=195)

            if compare_labels:
                st.markdown('<div class="cs-sec-hdr">Side-by-Side Comparison Across Selected Models</div>', unsafe_allow_html=True)
                items = [(lbl, MODEL_OPTIONS[lbl]) for lbl in compare_labels if lbl in MODEL_OPTIONS]
                for start in range(0, len(items), 3):
                    row_cols = st.columns(min(3, len(items) - start), gap="medium")
                    for col, (lbl, key) in zip(row_cols, items[start : start + 3]):
                        with col:
                            with st.container(border=True):
                                st.markdown(f"**{lbl}**")
                                try:
                                    r_cmp = (
                                        res
                                        if key == m_key
                                        else predict_single(user_text, key, normalizer, use_normalizer=use_normalizer)
                                    )
                                    s_label = str(r_cmp["sentiment"])
                                    s_color = SENTIMENT_COLORS.get(s_label, "#64748B")
                                    st.markdown(
                                        f"<div class='cs-pill-row'>"
                                        f"<span class='cs-sent-pill' style='background:{s_color}18;color:{s_color};border:1px solid {s_color}66;'>"
                                        f"{s_label} · {r_cmp['confidence']:.1%}</span> "
                                        f"<span style='font-size:0.8rem;color:#475569;'>{r_cmp['latency_ms']:.1f} ms · {r_cmp['switch_points']} switches</span>"
                                        f"</div>",
                                        unsafe_allow_html=True,
                                    )
                                    st.markdown(
                                        render_colored_tokens(
                                            r_cmp["raw_tokens"], r_cmp["lid_tags"], r_cmp["norm_tokens"]
                                        ),
                                        unsafe_allow_html=True,
                                    )
                                except Exception as exc:
                                    st.warning(str(exc))
        except Exception as exc:
            st.error(f"Could not process input: {exc}")

    if uploaded is not None:
        try:
            if uploaded.name.endswith(".csv"):
                df_in = pd.read_csv(uploaded)
                col_name = next((c for c in ("text", "sentence", "input") if c in df_in.columns), df_in.columns[0])
                lines = df_in[col_name].dropna().astype(str).tolist()
            else:
                lines = [ln.strip() for ln in io.StringIO(uploaded.getvalue().decode("utf-8")).readlines() if ln.strip()]

            rows_out = []
            m_key = MODEL_OPTIONS[selected_label]
            for ln in lines[:50]:
                r = predict_single(ln, m_key, normalizer, use_normalizer=use_normalizer)
                rows_out.append(
                    {
                        "input": ln,
                        "normalized": r["norm_text"],
                        "lid_tags": " ".join(r["lid_tags"]),
                        "sentiment": r["sentiment"],
                        "confidence": round(float(r["confidence"]), 4),
                        "latency_ms": round(float(r["latency_ms"]), 2),
                    }
                )
            with st.container(border=True):
                st.markdown(f"**Batch Results ({len(rows_out)} rows)**")
                st.dataframe(pd.DataFrame(rows_out), width="stretch")
        except Exception as exc:
            st.error(f"Batch upload error: {exc}")


def _matches_filter(query: str, *texts: str) -> bool:
    if not query.strip():
        return True
    q = query.strip().lower()
    return any(q in t.lower() for t in texts)


def render_cheatsheet_tab() -> None:
    """Tab 2: Three-column cheat-sheet guide inspired by Snowflake Cheat Sheet."""
    query = st.text_input(
        "Filter Reference Sections",
        placeholder="Type a keyword (e.g., arabizi, marbert, multitask, fertility, make, transformer)...",
    )

    norm_eval = load_json_safe("normalizer_eval.json")
    tok_study = load_json_safe("tokenization_study.json")
    master = load_json_safe("master_comparison.json")

    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown('<div class="cs-sec-hdr">Arabizi & Tokenization</div>', unsafe_allow_html=True)

        if _matches_filter(query, "arabizi franco numerals digraphs normalization elongation"):
            with st.expander("1. Franco / Arabizi Rules & Digraphs", expanded=True):
                st.markdown("1-to-1 token alignment preserves LID tag indices.")
                st.code(
                    "# Apostrophe & consonant digraphs\n"
                    "3' -> غ   7' -> خ   6' -> ظ   sh -> ش\n"
                    "kh -> خ   gh -> غ   th -> ث   ch -> تش\n"
                    "# Context-aware numeral rules\n"
                    "3->ع  7->ح  5->خ  2->ء  8->غ  9->ق  6->ط\n"
                    "# Elongation + dialect canonicalization\n"
                    "gedaaaan -> جدا   كدة -> كده   علشان -> عشان",
                    language="text",
                )

        if _matches_filter(query, "normalizer eval exact match cer lexicon ranker"):
            with st.expander("2. Normalizer Gold Evaluation", expanded=True):
                if norm_eval:
                    n_rows = [
                        {
                            "Stage": name,
                            "Exact Match": f"{norm_eval[k]['exact_match']:.3f}",
                            "CER": f"{norm_eval[k]['cer']:.3f}",
                            "Pairs": norm_eval[k]["n_pairs"],
                        }
                        for k, name in [
                            ("rule_only", "Rule-Only"),
                            ("lexicon_plus_rule", "Lexicon + Rule"),
                            ("lexicon_plus_ranker_plus_rule", "Lexicon + Ranker + Rule"),
                        ]
                        if k in norm_eval
                    ]
                    st.dataframe(pd.DataFrame(n_rows), hide_index=True, width="stretch")
                else:
                    st.caption("Run `make eval_all` to generate normalizer_eval.json.")

        if _matches_filter(query, "tokenizer fertility subwords xlm-r marbert mbert oov"):
            with st.expander("3. Tokenizer Fertility Study", expanded=True):
                if tok_study and "fertility" in tok_study:
                    fert_rows = [
                        {
                            "Tokenizer": name,
                            "AR": f"{vals['arabic_mean_subwords']:.2f}",
                            "EN": f"{vals['english_mean_subwords']:.2f}",
                            "Franco Raw": f"{vals['franco_raw_mean_subwords']:.2f}",
                            "Franco Norm": f"{vals['franco_normalized_mean_subwords']:.2f}",
                        }
                        for name, vals in tok_study["fertility"].items()
                    ]
                    st.dataframe(pd.DataFrame(fert_rows), hide_index=True, width="stretch")
                st.markdown(
                    '<div class="cs-tip"><b>Key Finding:</b> Normalizing Franco to Arabic cuts '
                    '<b>MARBERTv2</b> fertility from <code>3.56</code> down to <code>1.51</code> subwords/word.</div>',
                    unsafe_allow_html=True,
                )

    with col2:
        st.markdown('<div class="cs-sec-hdr">Three Model Families</div>', unsafe_allow_html=True)

        if _matches_filter(query, "model 1 scratch transformer pre-ln decoder causal attention char"):
            with st.expander("1. Model 1: Scratch Transformer", expanded=True):
                st.markdown("Built solely with PyTorch primitives (`nn.Linear`, `nn.LayerNorm`, `torch.matmul`).")
                st.code(
                    "# Pre-LN Encoder + Optional Char-CNN\n"
                    "x = word_emb(tokens) + pos_enc(tokens)\n"
                    "if use_char_features:\n"
                    "    x = proj(cat([x, char_cnn(chars)], dim=-1))\n"
                    "# Decoder + causal mask verified in tests/\n"
                    "scores = (Q @ K.transpose(-2, -1)) / sqrt(d_k)\n"
                    "attn = softmax(scores.masked_fill(mask == 0, -1e9))",
                    language="python",
                )

        if _matches_filter(query, "model 2 xlm-r marbert mbert pretrained subword alignment -100"):
            with st.expander("2. Model 2: Pretrained Encoders", expanded=True):
                st.markdown("Single-task fine-tuning across `MARBERTv2`, `xlm-roberta-base`, and `mBERT`.")
                st.code(
                    "# Word -> Subword Alignment\n"
                    "for word_id in encoding.word_ids():\n"
                    "    # Label first subword; ignore rest with -100\n"
                    "    label = word_tag if word_id != prev else -100",
                    language="python",
                )

        if _matches_filter(query, "model 3 multitask fixed uncertainty negative transfer"):
            with st.expander("3. Model 3: Multitask XLM-R", expanded=True):
                st.markdown("One shared `xlm-roberta-base` encoder with LID + Sentiment heads.")
                st.code(
                    "# Alternating Task Batching + Weighting\n"
                    "L_total = w_lid * L_lid + w_sent * L_sent\n"
                    "# Uncertainty option (Kendall et al.):\n"
                    "L_i_weighted = 0.5 * exp(-s_i) * L_i + 0.5 * s_i",
                    language="python",
                )

    with col3:
        st.markdown('<div class="cs-sec-hdr">Benchmarks & Commands</div>', unsafe_allow_html=True)

        if _matches_filter(query, "benchmark results f1 accuracy seeds comparison"):
            with st.expander("1. Saved 3-Seed Test F1 Snapshot", expanded=True):
                if master:
                    snap_rows = []
                    for key, label in [
                        ("model1", "Model 1 (Scratch)"),
                        ("model2_marbert", "Model 2 (MARBERTv2)"),
                        ("model2_xlmr", "Model 2 (XLM-R)"),
                        ("model2_mbert", "Model 2 (mBERT)"),
                    ]:
                        lid_m = master["single_task"].get(f"{key}_lid", {})
                        snt_m = master["single_task"].get(f"{key}_sentiment", {})
                        snap_rows.append(
                            {
                                "Model": label,
                                "LID F1": f"{lid_m.get('test_macro_f1', {}).get('mean', 0.0):.3f}",
                                "Sent F1": f"{snt_m.get('test_macro_f1', {}).get('mean', 0.0):.3f}",
                            }
                        )
                    for key, label in [
                        ("model3_fixed", "Model 3 (Fixed)"),
                        ("model3_uncertainty", "Model 3 (Uncertainty)"),
                    ]:
                        mt = master.get("multitask", {}).get(key, {})
                        snap_rows.append(
                            {
                                "Model": label,
                                "LID F1": f"{mt.get('test_lid_macro_f1', {}).get('mean', 0.0):.3f}",
                                "Sent F1": f"{mt.get('test_sent_macro_f1', {}).get('mean', 0.0):.3f}",
                            }
                        )
                    st.dataframe(pd.DataFrame(snap_rows), hide_index=True, width="stretch")

        if _matches_filter(query, "make pytest streamlit commands cli reproduce"):
            with st.expander("2. CLI & Makefile Commands", expanded=True):
                st.code(
                    "# Run unit tests (attention, masks, shapes)\n"
                    "python -m pytest tests/ -v\n\n"
                    "# Full pipeline & evaluation\n"
                    "make train_all\n"
                    "make eval_all\n\n"
                    "# Launch Streamlit UI\n"
                    "python -m streamlit run src/app/streamlit_app.py",
                    language="bash",
                )

        if _matches_filter(query, "pro tip takeaway oral exam transfer pre-ln"):
            with st.expander("3. Key Takeaways & Study Notes", expanded=True):
                st.markdown(
                    """
                    <div class="cs-tip"><b>Pre-LN vs Post-LN:</b> Pre-LN stabilizes gradients without heavy warmup on small scratch datasets.</div>
                    <div class="cs-tip"><b>Multitask Transfer:</b> Uncertainty weighting narrows the Sentiment F1 gap with single-task XLM-R while sharing one encoder.</div>
                    <div class="cs-tip"><b>Test Integrity:</b> All hyperparameters are tuned strictly on <code>dev</code>; <code>test</code> runs once per final setup.</div>
                    """,
                    unsafe_allow_html=True,
                )


def render_benchmarks_tab() -> None:
    """Tab 3: Empirical multi-seed tables, F1 bar charts, and saved figures explorer."""
    master = load_json_safe("master_comparison.json")
    if master:
        rows = []
        for key, label in [
            ("model1", "Model 1 · Scratch Transformer"),
            ("model2_marbert", "Model 2 · MARBERTv2"),
            ("model2_xlmr", "Model 2 · XLM-RoBERTa"),
            ("model2_mbert", "Model 2 · mBERT"),
        ]:
            lid_d = master["single_task"].get(f"{key}_lid", {})
            snt_d = master["single_task"].get(f"{key}_sentiment", {})
            rows.append(
                {
                    "Model": label,
                    "LID Test F1": round(lid_d.get("test_macro_f1", {}).get("mean", 0.0), 4),
                    "LID Test Acc": round(lid_d.get("test_accuracy", {}).get("mean", 0.0), 4),
                    "Sent Test F1": round(snt_d.get("test_macro_f1", {}).get("mean", 0.0), 4),
                    "Sent Test Acc": round(snt_d.get("test_accuracy", {}).get("mean", 0.0), 4),
                }
            )
        for key, label in [
            ("model3_fixed", "Model 3 · Multitask Fixed"),
            ("model3_uncertainty", "Model 3 · Multitask Uncertainty"),
        ]:
            mt = master.get("multitask", {}).get(key, {})
            rows.append(
                {
                    "Model": label,
                    "LID Test F1": round(mt.get("test_lid_macro_f1", {}).get("mean", 0.0), 4),
                    "LID Test Acc": round(mt.get("test_lid_accuracy", {}).get("mean", 0.0), 4),
                    "Sent Test F1": round(mt.get("test_sent_macro_f1", {}).get("mean", 0.0), 4),
                    "Sent Test Acc": round(mt.get("test_sent_accuracy", {}).get("mean", 0.0), 4),
                }
            )

        df_bench = pd.DataFrame(rows)
        t_col, c_col = st.columns([1.25, 1.0], gap="medium")
        with t_col:
            with st.container(border=True):
                st.markdown('<div class="cs-sec-hdr">3-Seed Test Results (results/master_comparison.json)</div>', unsafe_allow_html=True)
                st.dataframe(df_bench, hide_index=True, width="stretch")
        with c_col:
            with st.container(border=True):
                st.markdown('<div class="cs-sec-hdr">Macro-F1 Comparison</div>', unsafe_allow_html=True)
                st.bar_chart(df_bench.set_index("Model")[["LID Test F1", "Sent Test F1"]], height=260)

    st.markdown('<div class="cs-sec-hdr">Project Visualizations (figures/)</div>', unsafe_allow_html=True)
    existing_figs = [(title, FIGURES_DIR / fname) for title, fname in GALLERY_FIGURES if (FIGURES_DIR / fname).exists()]
    if existing_figs:
        fig_map = {title: path for title, path in existing_figs}
        f_col1, f_col2 = st.columns([2, 1])
        chosen_fig = f_col1.selectbox("Select Figure", list(fig_map.keys()))
        show_grid = f_col2.checkbox("Show all figures in 2-column grid", value=False)
        if not show_grid:
            chosen_path = fig_map[chosen_fig]
            with st.container(border=True):
                st.markdown(f"**{chosen_fig}** (`{chosen_path.name}`)")
                st.image(chosen_path.read_bytes())
        else:
            for start in range(0, len(existing_figs), 2):
                g_cols = st.columns(2, gap="medium")
                for col, (title, path) in zip(g_cols, existing_figs[start : start + 2]):
                    with col:
                        with st.container(border=True):
                            st.markdown(f"**{title}** (`{path.name}`)")
                            st.image(path.read_bytes())


def render_rag_tab() -> None:
    """Tab 4: Documentation-grounded RAG assistant in clean 2-column layout."""
    q_col, a_col = st.columns([1.0, 1.4], gap="medium")

    with q_col:
        with st.container(border=True):
            st.markdown('<div class="cs-sec-hdr">Ask Documentation RAG</div>', unsafe_allow_html=True)
            st.caption("FAISS + Multilingual MiniLM over `docs/app_docs/` — abstains when ungrounded.")
            sample_q = st.selectbox(
                "Sample Questions",
                [
                    "How is Model 1 implemented without nn.Transformer?",
                    "How does the Franco/Arabizi normalizer preserve token alignment?",
                    "What datasets are used and how are test splits protected?",
                    "Compare Model 2 MARBERTv2 vs Model 3 Multitask results.",
                ],
            )
            q = st.text_area("Your Question:", value=sample_q, height=90)
            top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=5, value=3)
            ask_clicked = st.button("Ask Documentation Assistant", type="primary", width="stretch")

    with a_col:
        with st.container(border=True):
            st.markdown('<div class="cs-sec-hdr">Grounded Answer & Citations</div>', unsafe_allow_html=True)
            if ask_clicked:
                rag = load_rag()
                out = rag.answer(q, top_k=top_k)
                if out["abstained"]:
                    st.warning(out["answer"])
                else:
                    st.success(out["answer"])
                with st.expander("Retrieved Documentation Chunks & Cosine Similarity Scores", expanded=True):
                    for item in out["retrieved"]:
                        st.markdown(f"**{item['source_file']} · {item['section']}** — similarity: `{item['score']:.3f}`")
                        st.code(item["text"], language="markdown")
            else:
                st.info("Select a sample question or enter your own on the left, then click **Ask Documentation Assistant**.")


def main() -> None:
    st.set_page_config(
        page_title="CSW Analyzer & Reference Hub",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_clean_css()
    selected_label, compare_labels, use_normalizer = render_sidebar()

    normalizer = load_normalizer()
    device_label = str(get_device()).upper()

    st.markdown(
        f"""
        <div class="cs-hero">
          <div class="cs-eyebrow">Cross-Lingual NLP Suite</div>
          <h1>Cross-Lingual Code-Switching Analyzer</h1>
          <p>Arabic, Franco/Arabizi, and English Token Language Identification, Script Normalization, and Sentiment Analysis</p>
          <span class="cs-badge">3 Tasks: LID · Normalization · Sentiment</span>
          <span class="cs-badge">6 Saved Checkpoints</span>
          <span class="cs-badge">Device: {device_label}</span>
          <span class="cs-badge">Offline HF Cache</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_analyze, tab_sheet, tab_bench, tab_rag = st.tabs(
        [
            "Live Analyzer",
            "Model & NLP Reference",
            "Benchmarks & Figures",
            "Documentation RAG",
        ]
    )

    with tab_analyze:
        render_analyzer_tab(normalizer, selected_label, compare_labels, use_normalizer)
    with tab_sheet:
        render_cheatsheet_tab()
    with tab_bench:
        render_benchmarks_tab()
    with tab_rag:
        render_rag_tab()


if __name__ == "__main__":
    main()
