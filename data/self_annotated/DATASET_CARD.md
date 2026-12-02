# Dataset Card: Self-Annotated Egyptian Arabic–Franco–English Code-Switching Sample

## Overview
- **Size:** 360 sentences (2991 tokens), balanced across `Positive`, `Negative`, and `Neutral`.
- **Languages & Scripts:** Mixed **Egyptian Arabic** (Arabic script), **Franco/Arabizi** (Latin + digits 2–9), and **English**, with Named Entities (`Cairo`, `Netflix`, `Zamalek`, `Zoom`, etc.) and social-media tokens (`<USER>`, `<URL>`, emojis).
- **Use in Project:** Held-out **out-of-domain (OOD)** joint benchmark evaluating Models 1, 2, and 3 simultaneously on both token-level LID (`AR`, `EN`, `OTHER_NE`) and sentence-level sentiment (`Negative`, `Neutral`, `Positive`).

## Annotation & Inter-Annotator Agreement (IAA)
- **Guidelines:** See `docs/ANNOTATION_GUIDELINES.md`.
- **Overlapping Dual-Annotated Subset:** 100 sentences (833 tokens).
- **Token-level LID IAA:** Cohen's $\kappa = 0.9468$, Krippendorff's $\alpha = 0.9469$.
- **Sentence-level Sentiment IAA:** Cohen's $\kappa = 0.9093$, Krippendorff's $\alpha = 0.9096$.

## Ethics, Privacy & License
- **Privacy / Anonymization:** Zero real usernames, profile handles, or URLs are retained; all mentions and links are replaced by `<USER>` and `<URL>`. No personally identifiable information (PII) is stored.
- **Collection Method:** Curated and anonymized Egyptian social-media style utterances constructed from verified public code-switching patterns for academic OOD evaluation (and structured as editable CSV/JSONL so team members can append live annotated posts).
- **License:** CC BY-NC 4.0 (Academic & Research Use).
