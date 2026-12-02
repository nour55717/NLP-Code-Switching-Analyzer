# Live Demo Script & Fallback Plan (`slides/DEMO_SCRIPT.md`)

**Target Duration:** 2 minutes inside the 5–7 minute presentation.
**Launch Command:** `make app` (or `python -m streamlit run src/app/streamlit_app.py`)

---

## Step 1: Mixed Arabic + Franco + English Positive Example
- **Exact Input to Type:**
  `el movie كانت gamda gedaaaan 😍`
- **Expected Behavior:**
  - Token Tags: `el` (`AR`), `movie` (`EN`), `كانت` (`AR`), `gamda` (`AR`), `gedaaaan` (`AR`), `😍` (`OTHER_NE`)
  - Normalized Text: `ال movie كانت جامده جدا 😍` (notice `movie` is preserved by the English guard!)
  - Predicted Sentiment: **`Positive`** with high confidence; side-by-side comparison shows latency (~5–15 ms for Model 1 vs. ~30–80 ms for XLM-R/Multitask).

## Step 2: Negated Franco Negative Example + Named Entity
- **Exact Input to Type:**
  `el service fe Cairo was msh kwayes khales 😡`
- **Expected Behavior:**
  - `Cairo` tagged `OTHER_NE` (case preserved by preprocessor), `service`/`was` tagged `EN`, `msh kwayes khales` normalized to `مش كويس خالص`, sentiment **`Negative`**.

## Step 3: Batch File Upload
- Upload `data/self_annotated/self_annotated.csv` (first 50 rows processed live into a downloadable table).

## Step 4: Documentation RAG Tab (Retrieval + Groundedness + Abstention)
1. **In-scope Query:** `How is Model 1 implemented without nn.Transformer?`
   - **Expected:** Displays top-3 chunks from `models_and_limitations.md` with cosine similarity scores (`> 0.26`) and grounded bullet answer with citations.
2. **Multilingual Query:** `ما هي اللغات التي يدعمها الشات بوت؟`
   - **Expected:** Retrieves `faq.md` via multilingual MiniLM embeddings.
3. **Out-of-Scope Abstention Probe:** `Who won the 2022 FIFA World Cup final?`
   - **Expected:** Similarity falls below `0.26` $\rightarrow$ displays explicit warning: *"not covered in the application documentation"*.

---

## Fallback Plan (If Live Demo Fails)
- Keep pre-rendered outputs ready in `figures/` (`eda_label_distributions.png`, `tokenizer_fertility.png`, `model1_attention_heatmap.png`, `error_breakdown_lid.png`, `robustness_switching_ratio.png`) and pre-recorded screenshots/screen-capture of the Streamlit UI tabs before presentation day.
- If GPU memory is busy during presentation, switch Model 2/3 off or run `Model 1` + `Model 3` alone in CPU mode (<100 ms/sentence).
