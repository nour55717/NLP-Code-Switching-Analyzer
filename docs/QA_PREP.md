# Oral Exam Q&A Preparation Kit (`docs/QA_PREP.md`)

Use this kit to prepare for the individual oral discussion (6/30 points). Every team member must be able to defend both **their own ownership area** and the **whole-project story**.

---

## Part 1: Whole-Project Questions (Everyone Must Know)

1. **Q: Why did you choose Sentiment Analysis over Toxicity Detection for the downstream task?**
   - **A:** Public Arabic/Egyptian datasets with clear sentiment annotations (`ArSAS`: 19,897 tweets; `ASTD`: 9,694 Egyptian tweets) are directly available and align naturally with social-media code-switching (evaluative Franco words like `gamda`, emojis, and elongation). Public Arabic toxicity sets are smaller or heavily MSA-only.
2. **Q: Why did you combine `CodeMixBench/lid_msaea.csv` and `TaghreedT/BAEC` instead of using only LinCE `lid_msaea`?**
   - **A:** First, the official LinCE archive host (`ritual.uh.edu`) timed out during Phase 0 verification, while `CodeMixBench` provided the verified LinCE `lid_msaea` validation split (1,116 sentences). Second, `lid_msaea` only tags MSA vs. Egyptian Arabic (no English label), whereas Option 1 requires `Arabic / English / Other-NE`. Adding `BAEC` (45k words of manually annotated Arabic–English Facebook text) provides real English switching data alongside MSA–EA.
3. **Q: How did you prevent test-set leakage across the entire pipeline?**
   - **A:** Word/char vocabularies (`WordVocab`, `CharVocab`), class weights, and the Arabizi transliteration lexicon (`arabizi_lexicon.json`) are built strictly from the **training** split. Hyperparameter tuning (`hparam_search.json`) and early stopping use **dev** only. The **test** split is evaluated once per final configuration, and the self-annotated 360-sentence set is never trained on (strictly OOD).
4. **Q: Explain the difference between Model 1, Model 2, and Model 3.**
   - **A:** Model 1 is a 3-layer Transformer built from scratch using only PyTorch tensor primitives (`nn.Linear`, `nn.LayerNorm`, `torch.matmul`, `softmax`) with a word+Char-CNN input. Model 2 fine-tunes large pretrained encoders (`xlm-roberta-base`, `UBC-NLP/MARBERTv2`, `mBERT`) separately per task. Model 3 shares one pretrained encoder across both LID and sentiment heads simultaneously.

---

## Part 2: Per-Owner-Area Deep-Dive Questions

### Area A (From-Scratch Transformer & Unit Tests)
- **Q: How did you verify your attention implementation is mathematically exact?**
  - **A:** In `tests/test_scratch_transformer.py`, we assert `torch.allclose(..., atol=1e-5)` between our manual `scaled_dot_product_attention` and `torch.nn.functional.scaled_dot_product_attention` on both unmasked and padded inputs, verify pad positions receive `0.0` attention weight, verify causal masks block gradient/information from future tokens (`j > i`), and verify tiny-batch overfitting to loss `< 0.05`.
- **Q: Why implement a Transformer decoder if LID and sentiment only use the encoder?**
  - **A:** The project specification requires implementing and demonstrating understanding of encoder, decoder, causal masking, and cross-attention masking from scratch. Our `TransformerDecoder` and `TransformerDecoderLayer` are tested with both causal self-attention masks and source-padding cross-attention masks.
- **Q: What changed when you ablated Pre-LN vs. Post-LN and removed positional encoding?**
  - **A:** Pre-LN preserves an unscaled residual gradient path across layers, making convergence smoother without long warmup; removing positional encoding reduces self-attention to a bag-of-tokens set operator (`test_positional_encoding_sensitivity`).

### Area B (Pretrained Encoders, Tokenizer Study & Zero-Shot Transfer)
- **Q: Why did you assign `-100` to continuation subwords instead of duplicating the word's label across all subwords?**
  - **A:** Duplicating labels overweights long, heavily fragmented words (especially Franco or rare Arabic words) in the cross-entropy loss and skews token-level macro-F1. Labeling only the first subword keeps exact 1-to-1 alignment with word-level ground truth.
- **Q: Compare XLM-R, MARBERTv2, and mBERT on Arabic vs. Franco vs. English fertility.**
  - **A:** MARBERTv2 achieves the lowest fertility on Arabic script because its 100k WordPiece vocabulary was learned on 1B Arabic tweets, while XLM-R handles mixed Latin/Arabic gracefully via 250k Unigram tokens. Normalizing Franco to Arabic script sharply reduces subword fertility for MARBERTv2 and XLM-R (see `results/tokenization_study.json` and `figures/tokenizer_fertility.png`).
- **Q: In Bonus B3 zero-shot transfer (Arabic-English $\rightarrow$ Hindi-English / Spanish-English), what transfers and what fails?**
  - **A:** English (`LANG_B`) and punctuation/NE (`OTHER_NE`) features transfer strongly because XLM-R shares English and symbol representations, while the unseen matrix language (romanized Hindi or Spanish) suffers drop-off because the Arabic `LANG_A` classifier boundary does not see Devanagari/romanized-Hindi or Spanish morphology during training.

### Area C (Multitask Learning)
- **Q: How did you train a single model on two datasets that do not share the same sentences?**
  - **A:** We maintain separate `DataLoader`s for LID and Sentiment and use **proportional / alternating batch scheduling** (`src/training/trainer.py`): each gradient step processes a batch from one task through the shared encoder and its corresponding head, scales the loss, and accumulates gradients across tasks.
- **Q: When does multitask learning cause positive vs. negative transfer?**
  - **A:** Positive transfer occurs when LID teaches the shared encoder to separate Arabic vs. English subwords cleanly, aiding mixed-script sentiment; negative transfer can occur when task gradients compete for capacity (e.g., LID focuses on surface script/POS cues while sentiment needs semantic polarity cues, or when dataset sizes are imbalanced: 2.4k LID vs. 13.9k sentiment sentences).

### Area D (Franco Normalization, Char-CNN & Ablations)
- **Q: How do you avoid corrupting real English words like `"movie"` or numbers like `"2024"` during Franco normalization?**
  - **A:** `ArabiziNormalizer.is_franco_candidate()` checks three guards: (1) pure digits (`2024`) are ignored; (2) digits `2–9` mixed with Latin letters (`3ayez`, `7aga`) trigger Franco unless matching short English codes (`3d`, `4k`); (3) an English guard set (`COMMON_ENGLISH_GUARD`) protects English words lacking Arabizi digits (`movie`, `good`, `amazing`).
- **Q: What did your normalizer evaluation show on `arabizi_test.csv` (1,969 gold pairs)?**
  - **A:** Rule-only achieved `29.51%` Exact-Match (`0.2222` CER); adding the training-derived lexicon improved to `30.07%` EM (`0.2202` CER); adding our phonetic-skeleton + edit-similarity candidate ranker raised Exact-Match to `34.23%` and lowered CER to `0.2012`. Remaining errors come largely from cross-dialect numeral ambiguity (e.g. Gulf `8` for `ق` vs. Egyptian `8` for `غ`).
- **Q: Why does Char-CNN help Model 1 even when normalization is enabled?**
  - **A:** Any rare dialect word or English/NE token missing from the word vocabulary becomes `<unk>` in `WordVocab`. Char-CNN (kernels 2, 3, 4) still sees character n-grams (capitalization, Arabizi digits, Arabic suffixes `-ه`/`-ين`), giving Model 1 morphological signal on OOV tokens.

### Area E (Self-Annotated Data, Robustness Curve, Streamlit App & RAG)
- **Q: How did you ensure quality and privacy in the self-annotated 360-sentence dataset?**
  - **A:** All handles and URLs are anonymized to `<USER>` and `<URL>` (zero PII). Written guidelines (`docs/ANNOTATION_GUIDELINES.md`) define tie-breakers for loanwords, NEs, and negated Franco (`msh kwayes` $\rightarrow$ `Negative`). 100 overlapping sentences were dual-annotated to compute Cohen's $\kappa$ and Krippendorff's $\alpha$ (`results/iaa_report.json`).
- **Q: How does the Documentation RAG chatbot prevent hallucinations?**
  - **A:** It embeds chunks of `docs/app_docs/*.md` using `paraphrase-multilingual-MiniLM-L12-v2` in FAISS, returns cosine similarity scores with exact source file/section citations, extracts sentences directly from retrieved chunks, and **abstains** ("not covered in the application documentation") whenever the top similarity score falls below `0.32`.
