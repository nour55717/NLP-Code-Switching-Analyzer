# Citations & External Resources (`docs/CITATIONS.md`)

All external datasets, pretrained models, benchmarks, and software libraries used in this project are cited below.

---

## 1. Datasets & Benchmarks

1. **LinCE Benchmark (`lid_msaea`, `lid_hineng`, `lid_spaeng`)**
   - Aguilar, G., Kar, S., & Solorio, T. (2020). *LinCE: A Centralized Benchmark for Linguistic Code-switching Evaluation*. Proceedings of LREC 2020, pp. 1803–1813. https://aclanthology.org/2020.lrec-1.223/
2. **CodeMixBench (Verified LinCE Mirror)**
   - CodeMixBench Authors (2025). *CodeMixBench: Evaluating Code-Mixing Capabilities of LLMs Across 18 Languages*. EMNLP 2025. Hugging Face: `CodeMixBench/CodeMixBench` (Apache-2.0). arXiv:2507.18791.
3. **Bangor Arabic–English Code-Switching Corpus (BAEC)**
   - Tarmom, T., Teahan, W., Atwell, E., & Alsalka, M. A. (2020). *Compression versus traditional machine learning classifiers to detect code-switching in varieties and dialects: Arabic as a case study*. Natural Language Engineering, 26(6), 663–676. GitHub: `TaghreedT/BAEC`.
4. **ArSAS (Arabic Speech-Act and Sentiment Corpus)**
   - Elmadany, A., Mubarak, H., & Magdy, W. (2018). *ArSAS: An Arabic Speech-Act and Sentiment Corpus of Tweets*. OSACT 3 / LREC 2018. Hugging Face mirror: `arbml/ArSAS`.
5. **ASTD (Arabic Sentiment Tweets Dataset)** *(verified / cited as comparison candidate)*
   - Nabil, M., Aly, M., & Atiya, A. (2015). *ASTD: Arabic Sentiment Tweets Dataset*. EMNLP 2015. GitHub: `mahmoudnabil/ASTD`, Hugging Face mirror: `arbml/ASTD`.
6. **Arabizi Transliteration Corpus**
   - ARBML Community. *Arabizi Transliteration Dataset*. Hugging Face: `arbml/Arabizi_Transliteration`.

---

## 2. Pretrained Models

1. **XLM-RoBERTa (`xlm-roberta-base`)**
   - Conneau, A., Khandelwal, K., Goyal, N., Chaudhary, V., Wenzek, G., Guzmán, F., Grave, E., Ott, M., Zettlemoyer, L., & Stoyanov, V. (2020). *Unsupervised Cross-lingual Representation Learning at Scale*. ACL 2020.
2. **MARBERTv2 (`UBC-NLP/MARBERTv2`)**
   - Abdul-Mageed, M., Elmadany, A., & Nagoudi, E. M. B. (2021). *ARBERT & MARBERT: Deep Bidirectional Transformers for Arabic*. ACL-IJCNLP 2021.
3. **Multilingual BERT (`bert-base-multilingual-cased`)**
   - Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding*. NAACL 2019.
4. **Multilingual Sentence Embeddings (`paraphrase-multilingual-MiniLM-L12-v2`)** *(for Bonus B2 RAG)*
   - Reimers, N., & Gurevych, I. (2020). *Making Monolingual Sentence Embeddings Multilingual using Knowledge Distillation*. EMNLP 2020.

---

## 3. Core Software Libraries

- **PyTorch** (Paszke et al., 2019) — tensor computation and automatic differentiation (Model 1 implemented from primitives only; no `nn.Transformer*` or `nn.MultiheadAttention`).
- **Hugging Face `transformers` & `datasets`** (Wolf et al., 2020; Lhoest et al., 2021).
- **scikit-learn** (Pedregosa et al., 2011) & **seqeval** (Nakayama, 2018) — evaluation metrics.
- **Optuna** (Akiba et al., 2019) — hyperparameter tuning.
- **FAISS** (Johnson et al., 2019) & **Streamlit** — vector retrieval (RAG) and interactive application.
- **krippendorff** — inter-annotator agreement computation.
