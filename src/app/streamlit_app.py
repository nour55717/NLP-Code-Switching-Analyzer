"""Bonus B1 + B2: Interactive Streamlit Application wired to real saved checkpoints."""

from __future__ import annotations

import html
import io
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

TAG_COLORS = {
    "AR": "#1f77b4",
    "EN": "#e67e22",
    "OTHER_NE": "#7f8c8d",
}

MODEL_OPTIONS = {
    "Model 1: From-Scratch Transformer": "model1",
    "Model 2: Fine-Tuned XLM-RoBERTa": "model2_xlmr",
    "Model 2: Fine-Tuned MARBERTv2": "model2_marbert",
    "Model 3: Shared-Encoder Multitask (XLM-R)": "model3_fixed",
}


@st.cache_resource
def load_normalizer() -> ArabiziNormalizer:
    return ArabiziNormalizer.from_lexicon_file(PROCESSED_DIR / "arabizi_lexicon.json")


@st.cache_resource
def load_rag() -> DocumentationRAG:
    return DocumentationRAG()


@st.cache_resource
def load_model_bundle(model_key: str) -> Optional[dict]:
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

    if model_key in {"model2_xlmr", "model2_marbert"}:
        lid_dir = CHECKPOINTS_DIR / f"{model_key}_lid_seed42"
        sent_dir = CHECKPOINTS_DIR / f"{model_key}_sentiment_seed42"
        if not (lid_dir / "best.pt").exists() or not (sent_dir / "best.pt").exists():
            return None
        ck_l = torch.load(lid_dir / "best.pt", map_location=device, weights_only=True)
        ck_s = torch.load(sent_dir / "best.pt", map_location=device, weights_only=True)
        tok = AutoTokenizer.from_pretrained(ck_l["model_name"])
        m_l = PretrainedTaskModel(ck_l["model_name"], "lid", len(LID_LABELS), dropout=0.0).to(device)
        m_l.load_state_dict(ck_l["state_dict"])
        m_l.eval()
        m_s = PretrainedTaskModel(ck_s["model_name"], "sentiment", len(SENT_LABELS), dropout=0.0).to(device)
        m_s.load_state_dict(ck_s["state_dict"])
        m_s.eval()
        return {"kind": "pretrained", "tok": tok, "lid": m_l, "sent": m_s, "max_len": ck_l.get("max_len", 128), "device": device}

    if model_key == "model3_fixed":
        cdir = CHECKPOINTS_DIR / "model3_fixed_seed42"
        if not (cdir / "best.pt").exists():
            return None
        ck = torch.load(cdir / "best.pt", map_location=device, weights_only=True)
        tok = AutoTokenizer.from_pretrained(ck["model_name"])
        m = MultitaskEncoderModel(
            ck["model_name"], len(LID_LABELS), len(SENT_LABELS), dropout=0.0, loss_weighting=ck.get("loss_weighting", "fixed")
        ).to(device)
        m.load_state_dict(ck["state_dict"])
        m.eval()
        return {"kind": "multitask", "tok": tok, "model": m, "max_len": ck.get("max_len", 128), "device": device}

    return None


def predict_single(text: str, model_key: str, normalizer: ArabiziNormalizer) -> Dict[str, object]:
    raw_tokens = simple_social_tokenize(text)
    if not raw_tokens:
        raise ValueError("Input text produced zero tokens. Please enter at least one word.")

    prep_tokens = preprocess_tokens(raw_tokens, PreprocessConfig())
    norm_tokens, norm_infos = normalizer.normalize_tokens(prep_tokens)

    bundle = load_model_bundle(model_key)
    if bundle is None:
        raise FileNotFoundError(
            f"Checkpoint for '{model_key}' not found under checkpoints/. Run `make train_all` (or `make smoke` for Model 1)."
        )

    device = bundle["device"]
    t0 = time.perf_counter()

    if bundle["kind"] == "scratch":
        m_l, cfg_l, wv_l, cv_l = bundle["lid"]
        m_s, cfg_s, wv_s, cv_s = bundle["sent"]
        max_l = cfg_l["max_len"] - 8
        ids_l, mask_l, cids_l = batch_encode_scratch([norm_tokens], wv_l, max_l, cv_l, cfg_l.get("max_char_len", 16))
        ids_s, mask_s, cids_s = batch_encode_scratch([norm_tokens], wv_s, cfg_s["max_len"] - 8, cv_s, cfg_s.get("max_char_len", 16))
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
    return {
        "raw_tokens": raw_tokens,
        "norm_tokens": norm_tokens,
        "norm_text": " ".join(norm_tokens),
        "lid_tags": lid_tags,
        "sentiment": SENT_ID2LABEL[best_s],
        "confidence": float(s_probs[best_s]),
        "probs": {SENT_ID2LABEL[i]: float(s_probs[i]) for i in range(len(SENT_LABELS))},
        "latency_ms": latency_ms,
        "norm_sources": [info.source for info in norm_infos],
    }


def render_colored_tokens(tokens: List[str], tags: List[str], norm_tokens: List[str]) -> str:
    spans = []
    for tok, tag, ntok in zip(tokens, tags, norm_tokens):
        color = TAG_COLORS.get(tag, "#555")
        sub = f" → {html.escape(ntok)}" if ntok != tok else ""
        spans.append(
            f"<span style='display:inline-block;margin:3px;padding:4px 8px;border-radius:6px;"
            f"background:{color}22;border:1px solid {color};font-size:15px;'>"
            f"<b>{html.escape(tok)}</b><span style='color:#444;font-size:12px;'>{sub}</span> "
            f"<sup style='color:{color};font-weight:700;'>{tag}</sup></span>"
        )
    return "<div style='line-height:2.2;'>" + "".join(spans) + "</div>"


def main() -> None:
    st.set_page_config(page_title="Cross-Lingual Code-Switching Analyzer", layout="wide")
    st.title("Cross-Lingual Code-Switching Analyzer (Arabic · Franco · English)")
    normalizer = load_normalizer()

    tab_analyze, tab_rag = st.tabs(["Code-Switching Analyzer", "Documentation RAG Assistant"])

    with tab_analyze:
        st.sidebar.header("Model Configuration")
        selected_label = st.sidebar.selectbox("Primary Model", list(MODEL_OPTIONS.keys()))
        compare_all = st.sidebar.checkbox("Compare all available models side-by-side", value=True)

        example = st.selectbox(
            "Sample Presets",
            [
                "el movie كانت gamda gedan 😍",
                "el service fe Cairo was so boring w ta3ban 😡",
                "ana 3ayez check el schedule bokra on Zoom",
                "الفيلم ده ممتاز literally 10/10 🔥",
            ],
        )
        user_text = st.text_area("Enter mixed Arabic / Franco / English text:", value=example, height=90)
        uploaded = st.file_uploader("Or upload a .txt / .csv file for batch processing", type=["txt", "csv"])

        if st.button("Analyze Text", type="primary"):
            try:
                m_key = MODEL_OPTIONS[selected_label]
                res = predict_single(user_text, m_key, normalizer)
                c1, c2, c3 = st.columns(3)
                c1.metric("Predicted Sentiment", res["sentiment"])
                c2.metric("Confidence", f"{res['confidence']:.1%}")
                c3.metric("Inference Latency", f"{res['latency_ms']:.1f} ms")

                st.subheader("Token-Level Language Tags & Franco Normalization")
                st.markdown(render_colored_tokens(res["raw_tokens"], res["lid_tags"], res["norm_tokens"]), unsafe_allow_html=True)
                st.info(f"**Normalized Text:** {res['norm_text']}")

                if compare_all:
                    st.subheader("Side-by-Side Model Comparison")
                    cols = st.columns(len(MODEL_OPTIONS))
                    for col, (lbl, key) in zip(cols, MODEL_OPTIONS.items()):
                        with col:
                            st.markdown(f"**{lbl}**")
                            try:
                                r_cmp = predict_single(user_text, key, normalizer)
                                st.write(f"Sentiment: **{r_cmp['sentiment']}** ({r_cmp['confidence']:.1%})")
                                st.caption(f"Latency: {r_cmp['latency_ms']:.1f} ms")
                                st.markdown(
                                    render_colored_tokens(r_cmp["raw_tokens"], r_cmp["lid_tags"], r_cmp["norm_tokens"]),
                                    unsafe_allow_html=True,
                                )
                            except FileNotFoundError as exc:
                                st.warning(str(exc))
            except Exception as exc:
                st.error(f"Could not process input: {exc}")

        if uploaded is not None:
            try:
                if uploaded.name.endswith(".csv"):
                    df_in = pd.read_csv(uploaded)
                    col_name = "text" if "text" in df_in.columns else df_in.columns[0]
                    lines = df_in[col_name].dropna().astype(str).tolist()
                else:
                    lines = [ln.strip() for ln in io.StringIO(uploaded.getvalue().decode("utf-8")).readlines() if ln.strip()]

                rows_out = []
                m_key = MODEL_OPTIONS[selected_label]
                for ln in lines[:50]:
                    r = predict_single(ln, m_key, normalizer)
                    rows_out.append(
                        {
                            "input": ln,
                            "normalized": r["norm_text"],
                            "lid_tags": " ".join(r["lid_tags"]),
                            "sentiment": r["sentiment"],
                            "confidence": round(r["confidence"], 4),
                            "latency_ms": round(r["latency_ms"], 2),
                        }
                    )
                st.dataframe(pd.DataFrame(rows_out), use_container_width=True)
            except Exception as exc:
                st.error(f"Batch upload error: {exc}")

    with tab_rag:
        st.subheader("Documentation-Grounded Chatbot (FAISS + Multilingual MiniLM)")
        st.caption("Answers strictly from `docs/app_docs/` and explicitly states when information is absent.")
        q = st.text_input("Ask a question about the app, models, normalization, or limitations:", value="How is Model 1 implemented without nn.Transformer?")
        top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=5, value=3)
        if st.button("Ask Documentation Assistant"):
            rag = load_rag()
            out = rag.answer(q, top_k=top_k)
            if out["abstained"]:
                st.warning(out["answer"])
            else:
                st.success(out["answer"])
            with st.expander("Retrieved Documentation Chunks & Cosine Similarity Scores", expanded=True):
                for item in out["retrieved"]:
                    st.markdown(f"**{item['source_file']} § {item['section']}** — similarity: `{item['score']:.3f}`")
                    st.code(item["text"], language="markdown")


if __name__ == "__main__":
    main()
