# Code-Switching Analyzer User Guide & Features (`docs/app_docs/user_guide.md`)

## Overview
The **Cross-Lingual Code-Switching Analyzer** is an interactive NLP web application built with Streamlit that analyzes mixed Arabic-script, Franco/Arabizi (e.g., `3ayez`, `7aga`, `gamda`), and English social-media text in real time.

## Supported Tasks & Outputs
1. **Token-Level Language Identification (LID):** Assigns each token one of three tags:
   - **`AR`** (Arabic — includes Modern Standard Arabic, Egyptian Arabic script, and Franco/Arabizi words)
   - **`EN`** (English — Latin-script English words and technical terms)
   - **`OTHER_NE`** (Named Entities such as `Cairo` or `Netflix`, punctuation, emojis, numbers, and `<USER>` / `<URL>` placeholders)
2. **Franco / Dialect Normalization:** Converts Arabizi/Franco tokens (e.g., `3ayez` $\rightarrow$ `عايز`, `gedaaaan` $\rightarrow$ `جدا`) and dialect spelling variants (`كدة` $\rightarrow$ `كده`) into canonical Arabic script while keeping 1-to-1 token alignment and preserving English words untouched.
3. **Sentence-Level Sentiment Classification:** Predicts **`Negative`**, **`Neutral`**, or **`Positive`** along with softmax confidence scores.

## Input Modes
- **Single-Sentence / Multi-Line Input:** Enter text directly in the text area (example presets are provided).
- **Batch File Upload (`.txt` or `.csv`):** Upload a plain-text file (one sentence per line) or CSV file with a `text` column to inspect predictions across all lines and download results.
- **Model Selector & Side-by-Side Comparison:** Choose between **Model 1 (From-Scratch Transformer)**, **Model 2 (Fine-Tuned XLM-RoBERTa / MARBERTv2)**, and **Model 3 (Shared-Encoder Multitask XLM-R)**, or enable **Compare All Models** to view predictions, confidence, and inference latency (ms) side by side.
