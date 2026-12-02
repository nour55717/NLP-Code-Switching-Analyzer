# Frequently Asked Questions & Troubleshooting (`docs/app_docs/faq.md`)

## How do I launch the interactive app?
Run `make app` or `python -m streamlit run src/app/streamlit_app.py` from the repository root after running training (or `make smoke` for a quick Model 1 checkpoint).

## What happens if a checkpoint is missing?
The app displays a clear warning badge telling you which checkpoint folder is missing (`checkpoints/.../best.pt`) and instructs you to run `make train_all` or `make smoke`. It never displays fake or hard-coded predictions.

## Why does the normalizer keep words like "movie" or "2024" unchanged?
The normalizer includes an **English guard list** and a **pure-number check** so English words (`movie`, `amazing`) and standalone numbers (`2024`) are not corrupted into Arabic script, while true Franco words (`3ayez`, `gamda`, `gedaaaan`) are transliterated to Arabic script (`عايز`, `جامده`, `جدا`).

## How does the Documentation RAG Chatbot work?
The chatbot indexes all markdown files inside `docs/app_docs/` using multilingual sentence embeddings (`paraphrase-multilingual-MiniLM-L12-v2`) stored in a **FAISS** inner-product index. When you ask a question, it retrieves the top-$k$ chunks, displays similarity scores and source filenames, and synthesizes an answer strictly grounded in the retrieved text. If the maximum similarity falls below the confidence threshold (`0.26`), it explicitly replies that the answer is **not in the documentation**.

## What languages does the RAG chatbot support?
Because it uses `paraphrase-multilingual-MiniLM-L12-v2`, queries in both English and Arabic (or mixed queries) map to the same semantic vector space.
