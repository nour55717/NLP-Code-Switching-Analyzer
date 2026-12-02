# Dataset Limitations, Biases & Cleaning Audit (`docs/DATA_LIMITATIONS.md`)

This document accompanies Phase 1 EDA (`results/eda_summary.json` and `figures/eda_*.png`) and details the known limitations, domain biases, and cleaning decisions across all datasets used in the project.

---

## 1. Cleaning Audit Summary (from `results/eda_summary.json`)
- **`lince_msaea` (`CodeMixBench`):** 1,116 sentences, 0 missing, 0 malformed, 0 duplicates.
- **`baec` (`TaghreedT/BAEC`):** 194 raw Facebook posts yielded **2,321** cleaned `<=80`-token segments after escaping 5 malformed XML fragments (`<%` / unescaped `&`) and removing 78 duplicate segments.
- **`lince_hineng` & `lince_spaeng`:** 744 and 3,324 clean sentences (8 duplicates removed from `lid_spaeng`).
- **`arsas` (`arbml/ArSAS`):** 19,897 raw tweets $\rightarrow$ **18,590** clean 3-class tweets after removing 1,219 `Mixed` tweets and 88 exact duplicates.
- **`astd` (`arbml/ASTD`):** 9,694 raw tweets $\rightarrow$ **3,224** 3-class tweets after dropping 6,470 `Objective` tweets.
- **`arabizi_transliteration`:** 21,499 raw pairs $\rightarrow$ **19,690** unique pairs after removing 1,809 duplicates.

---

## 2. Honest Limitations & Biases

1. **Dialect & Script Coverage Gap:**
   - `lince_msaea` consists primarily of **Arabic-script** tweets mixing MSA (`lang1`, 13,317 tokens) and Egyptian Arabic (`lang2`, 4,100 tokens), with almost no English lexical switches (`EN`).
   - `BAEC` supplies genuine **Arabic–English** code-switching (including `<TEng>` transliterated English in Arabic script), but covers MSA + Egyptian + Gulf/Saudi Facebook posts rather than pure Egyptian Franco/Arabizi.
   - Spontaneous **Franco/Arabizi** (`3ayez`, `7aga`) is comparatively rare in public LID corpora (`143` tokens with embedded digits in LID vs. `9,132` in ArSAS, many of which are hashtags/URLs prior to masking). This makes our **self-annotated 360-sentence Ar–Franco–En OOD benchmark** and **`Arabizi_Transliteration`** evaluation essential.
2. **Domain & Platform Bias:**
   - `ArSAS`, `ASTD`, and `LinCE` are sourced from Twitter/X (~2014–2018), while `BAEC` is sourced from public Facebook pages. Models may overfit to Twitter-specific idioms, news hashtags (`#wyf2017`, `#russia2018`), and historical entities.
3. **Class Imbalance:**
   - Unified LID tokens are heavily skewed toward `AR` (`44,989` tokens, ~79.3%) vs. `OTHER_NE` (`7,505`, ~13.2%) and `EN` (`4,265`, ~7.5%).
   - ArSAS 3-class sentiment is imbalanced: `Negative` (`7,340`), `Neutral` (`6,870`), `Positive` (`4,380`). We address both with inverse-square-root class-weighted cross-entropy computed strictly from the training split and evaluate with **Macro-F1**.
4. **Cross-Dialect Arabizi Ambiguity:**
   - `arbml/Arabizi_Transliteration` mixes Egyptian and Levantine/Gulf transliteration conventions (e.g., `8` used for `ق` in Gulf vs. `غ` in Egyptian; `9` used for `ص` vs. `ق`), bounding rule-based exact-match accuracy unless dialect-specific priors are modeled.
5. **Annotation Noise & Label Mapping:**
   - Mapping `ambiguous` (164 tokens) and `mixed` (2 tokens) in `lid_msaea` into `OTHER_NE`, and dropping `Mixed` in ArSAS, introduces minor boundary noise that we document and revisit in Phase 7 error analysis.
