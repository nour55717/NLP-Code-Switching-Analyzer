# Models, Architecture & Limitations (`docs/app_docs/models_and_limitations.md`)

## Model Lineup
1. **Model 1 — From-Scratch Transformer (`ScratchTransformerModel`):**
   - Implemented purely from PyTorch primitives (`nn.Linear`, `nn.LayerNorm`, `nn.Embedding`, `torch.matmul`, `softmax`) without `nn.Transformer` or `nn.MultiheadAttention`.
   - Uses sinusoidal positional encoding, Pre-LN residual connections, word-level vocabulary built on the training split, and a multi-kernel **Char-CNN** feature branch (`kernels=2,3,4`) to handle Franco numerals and OOV tokens.
   - Separate checkpoints are trained for token-level LID and sentence-level sentiment.
2. **Model 2 — Fine-Tuned Multilingual & Arabic Encoders:**
   - Fine-tunes pretrained `xlm-roberta-base`, `UBC-NLP/MARBERTv2`, and `bert-base-multilingual-cased` backbones using first-subword label alignment (`-100` masking on continuation subwords) and mean pooling for sentiment.
3. **Model 3 — Shared-Encoder Multitask Model (`MultitaskEncoderModel`):**
   - Uses one shared `xlm-roberta-base` backbone with two task heads (LID + sentiment) trained jointly via proportional task batch sampling and either fixed or homoscedastic uncertainty loss weighting.

## Known Limitations
- **Dialect & Script Coverage:** Public training corpora (`CodeMixBench` LinCE `lid_msaea`, `BAEC`, `ArSAS`) contain comparatively fewer spontaneous Franco tokens than Arabic script; Model 1 relies more heavily on the Franco normalizer and Char-CNN for unseen Arabizi forms.
- **Sarcasm & Irony:** Sentence-level sentiment may misclassify sarcastic Egyptian expressions that mix positive adjectives with negative context.
- **Named Entities:** Ambiguous capitalized English words (e.g., brand names that are also common nouns like `Apple` or `Zoom`) can blur the boundary between `EN` and `OTHER_NE`.
- **Latency:** Pretrained encoders (`Model 2` and `Model 3`) have higher inference latency (~2–5× slower than `Model 1` on CPU) due to 12 Transformer layers (~163M–278M parameters).
