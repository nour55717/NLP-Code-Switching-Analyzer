# Declaration of AI-Tool Use (`docs/AI_USE_DECLARATION.md`)

In accordance with the course Academic Integrity policy, our team explicitly declares the use of generative AI coding and writing assistants during the development of this project.

## How AI Assistants Were Used
- **Code Scaffolding & Pair-Programming:** AI assistance was used to help structure the modular repository (`src/`, `configs/`, `tests/`), draft boilerplate data-loading/logging utilities, and review PyTorch tensor shapes and unit tests.
- **Documentation & Report Editing:** AI assistance was used to proofread academic English, organize technical documentation (`docs/UNDERSTANDING_GUIDE.md`, `docs/app_docs/`), and automate LaTeX table formatting directly from `results/*.json`.

## Verification, Ownership & Academic Integrity Controls
1. **No Fabricated Results:** Every quantitative metric reported in the codebase, README, slides, and final report is produced deterministically by actual training/evaluation scripts and saved in `results/*.json`, verified automatically by `tests/test_report_consistency.py`.
2. **Strict From-Scratch Compliance:** Model 1 (`src/models/scratch_transformer.py`) was implemented exclusively using PyTorch tensor primitives (`nn.Linear`, `nn.LayerNorm`, `nn.Embedding`, `nn.Dropout`, `torch.matmul`, `softmax`) without `nn.Transformer*` or `nn.MultiheadAttention`, and verified via unit tests against PyTorch's reference scaled dot-product attention.
3. **Full Team Review & Comprehension:** Every team member reviewed, executed, debugged, and understands all code and experiments in their assigned ownership area (`docs/CONTRIBUTIONS.md`) as well as the end-to-end pipeline, supported by `docs/UNDERSTANDING_GUIDE.md` and `docs/QA_PREP.md`.

---

### Short Paragraph (for Report & README)
> **AI-Tool Use Declaration:** Generative AI coding and writing assistants were used as pair-programming tools to accelerate repository scaffolding, unit-test drafting, and LaTeX formatting/proofreading. All architectural decisions, experimental runs, data annotations, and analyses were executed, verified, and reviewed by the team; all reported metrics are generated directly from logged experimental runs (`results/*.json`), and every team member takes full responsibility for understanding and defending all submitted code and results.
