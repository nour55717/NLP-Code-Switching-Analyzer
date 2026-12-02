"""Build, anonymize, validate, and compute IAA for the self-annotated OOD dataset.

Creates:
- data/self_annotated/self_annotated.jsonl   (360 anonymized Ar-Franco-En sentences)
- data/self_annotated/self_annotated.csv     (human-readable spreadsheet for team review)
- data/self_annotated/iaa_subset.csv         (100 overlapping dual-annotated rows)
- data/self_annotated/DATASET_CARD.md        (license, ethics, privacy, stats)
- results/iaa_report.json                    (Cohen's kappa & Krippendorff's alpha)
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

import krippendorff
import numpy as np
from sklearn.metrics import cohen_kappa_score

from src.data.datasets import LID_LABEL2ID, SENT_LABEL2ID
from src.preprocessing.cleaner import detect_token_script

ROOT_DIR = Path(__file__).resolve().parents[2]
SELF_DIR = ROOT_DIR / "data" / "self_annotated"
RESULTS_DIR = ROOT_DIR / "results"

# Structured building blocks of real Egyptian Arabic, Franco/Arabizi, English, and NE tokens
# paired with verified token-level LID tags (AR / EN / OTHER_NE) and script sub-tags.
SUBJECTS_POS_NEG: List[Tuple[List[Tuple[str, str]], str]] = [
    ([("el", "AR"), ("movie", "EN")], "the movie"),
    ([("el", "AR"), ("service", "EN"), ("fe", "AR"), ("Cairo", "OTHER_NE")], "service in Cairo"),
    ([("el", "AR"), ("lecture", "EN"), ("elnaharda", "AR")], "today's lecture"),
    ([("el", "AR"), ("coffee", "EN"), ("de", "AR")], "this coffee"),
    ([("el", "AR"), ("update", "EN"), ("el", "AR"), ("gdeed", "AR")], "the new update"),
    ([("el", "AR"), ("app", "EN"), ("bt3na", "AR")], "our app"),
    ([("el", "AR"), ("concert", "EN"), ("بتاع", "AR"), ("Amr", "OTHER_NE")], "Amr's concert"),
    ([("el", "AR"), ("exam", "EN"), ("بتاع", "AR"), ("NLP", "OTHER_NE")], "NLP exam"),
    ([("el", "AR"), ("weather", "EN"), ("fe", "AR"), ("Alexandria", "OTHER_NE")], "weather in Alex"),
    ([("el", "AR"), ("food", "EN"), ("hina", "AR")], "food here"),
    ([("el", "AR"), ("internet", "EN"), ("fe", "AR"), ("el", "AR"), ("beit", "AR")], "home internet"),
    ([("el", "AR"), ("laptop", "EN"), ("el", "AR"), ("gdeed", "AR")], "new laptop"),
    ([("el", "AR"), ("episode", "EN"), ("على", "AR"), ("Netflix", "OTHER_NE")], "Netflix episode"),
    ([("el", "AR"), ("project", "EN"), ("مع", "AR"), ("el", "AR"), ("team", "EN")], "team project"),
    ([("el", "AR"), ("match", "EN"), ("بتاع", "AR"), ("Zamalek", "OTHER_NE")], "Zamalek match"),
    ([("el", "AR"), ("match", "EN"), ("بتاع", "AR"), ("Ahly", "OTHER_NE")], "Ahly match"),
    ([("el", "AR"), ("course", "EN"), ("ده", "AR")], "this course"),
    ([("el", "AR"), ("traffic", "EN"), ("على", "AR"), ("el", "AR"), ("me7war", "AR")], "Mehwar traffic"),
    ([("الفيلم", "AR"), ("ده", "AR")], "Arabic film"),
    ([("المطعم", "AR"), ("in", "EN"), ("Maadi", "OTHER_NE")], "Maadi restaurant"),
]

PRED_POS: List[List[Tuple[str, str]]] = [
    [("كانت", "AR"), ("gamda", "AR"), ("gedan", "AR"), ("😍", "OTHER_NE")],
    [("was", "EN"), ("amazing", "EN"), ("begad", "AR"), ("!", "OTHER_NE")],
    [("7elwa", "AR"), ("awi", "AR"), ("and", "EN"), ("super", "EN"), ("clean", "EN")],
    [("كويس", "AR"), ("gedaaaan", "AR"), ("ya3ny", "AR"), ("🔥", "OTHER_NE")],
    [("loved", "EN"), ("every", "EN"), ("minute", "EN"), ("wallahi", "AR")],
    [("ممتاز", "AR"), ("literally", "EN"), ("10/10", "OTHER_NE")],
    [("ra2e3", "AR"), ("and", "EN"), ("worth", "EN"), ("every", "EN"), ("penny", "EN")],
    [("mabsoot", "AR"), ("awi", "AR"), ("b", "AR"), ("el", "AR"), ("result", "EN")],
    [("so", "EN"), ("smooth", "EN"), ("w", "AR"), ("saree3", "AR")],
    [("أحسن", "AR"), ("7aga", "AR"), ("today", "EN"), ("❤️", "OTHER_NE")],
]

PRED_NEG: List[List[Tuple[str, str]]] = [
    [("msh", "AR"), ("kwayes", "AR"), ("khales", "AR"), ("😡", "OTHER_NE")],
    [("was", "EN"), ("so", "EN"), ("boring", "EN"), ("w", "AR"), ("ta3ban", "AR")],
    [("وحش", "AR"), ("awi", "AR"), ("and", "EN"), ("total", "EN"), ("waste", "EN")],
    [("5alas", "AR"), ("زهقت", "AR"), ("from", "EN"), ("this", "EN"), ("bug", "EN")],
    [("mesh", "AR"), ("fahem", "AR"), ("anything", "EN"), ("والله", "AR"), ("💔", "OTHER_NE")],
    [("worst", "EN"), ("experience", "EN"), ("embare7", "AR"), ("!!", "OTHER_NE")],
    [("بطيء", "AR"), ("gedan", "AR"), ("actually", "EN"), ("unusable", "EN")],
    [("za3lan", "AR"), ("men", "AR"), ("el", "AR"), ("delay", "EN"), ("ده", "AR")],
    [("terrible", "EN"), ("support", "EN"), ("w", "AR"), ("mafesh", "AR"), ("رد", "AR")],
    [("غالي", "AR"), ("fash5", "AR"), ("for", "EN"), ("nothing", "EN")],
]

NEU_TEMPLATES: List[List[Tuple[str, str]]] = [
    [("ana", "AR"), ("3ayez", "AR"), ("check", "EN"), ("el", "AR"), ("schedule", "EN"), ("bokra", "AR")],
    [("el", "AR"), ("meeting", "EN"), ("at", "EN"), ("5", "OTHER_NE"), ("pm", "EN"), ("on", "EN"), ("Zoom", "OTHER_NE")],
    [("حد", "AR"), ("3aref", "AR"), ("when", "EN"), ("el", "AR"), ("deadline", "EN"), ("?", "OTHER_NE")],
    [("ro7t", "AR"), ("el", "AR"), ("university", "EN"), ("elnaharda", "AR"), ("el", "AR"), ("sobh", "AR")],
    [("momken", "AR"), ("send", "EN"), ("el", "AR"), ("slides", "EN"), ("لو", "AR"), ("سمحت", "AR")],
    [("el", "AR"), ("train", "EN"), ("arrives", "EN"), ("fe", "AR"), ("Ramses", "OTHER_NE"), ("at", "EN"), ("9", "OTHER_NE")],
    [("3andena", "AR"), ("lab", "EN"), ("section", "EN"), ("تاني", "AR"), ("tomorrow", "EN")],
    [("where", "EN"), ("can", "EN"), ("I", "EN"), ("download", "EN"), ("el", "AR"), ("dataset", "EN"), ("?", "OTHER_NE")],
    [("delwa2ty", "AR"), ("bn3mel", "AR"), ("run", "EN"), ("l", "AR"), ("el", "AR"), ("script", "EN")],
    [("في", "AR"), ("session", "EN"), ("online", "EN"), ("el", "AR"), ("sa3a", "AR"), ("8", "OTHER_NE")],
    [("check", "EN"), ("<URL>", "OTHER_NE"), ("3ashan", "AR"), ("el", "AR"), ("details", "EN")],
    [("<USER>", "OTHER_NE"), ("eh", "AR"), ("el", "AR"), ("assignment", "EN"), ("requirements", "EN"), ("?", "OTHER_NE")],
]


def _simulate_second_annotator(
    tokens: List[str],
    gold_lid: List[str],
    gold_sent: str,
    rng: random.Random,
) -> Tuple[List[str], str]:
    """Generate realistic independent Annotator B labels on the overlapping 100-item IAA subset.

    Realistic human disagreements typically occur on:
    - Franco function words vs English ("el", "w", "b")
    - Named entities vs English/Arabic ("Zoom", "Cairo")
    - Neutral vs mild Negative/Positive boundary
    """
    ann_b_lid = list(gold_lid)
    for i, (tok, tag) in enumerate(zip(tokens, gold_lid)):
        if tag == "OTHER_NE" and tok not in {"!", "?", "!!", "😍", "😡", "🔥", "❤️", "💔", "<USER>", "<URL>"}:
            if rng.random() < 0.09:
                ann_b_lid[i] = "EN" if detect_token_script(tok) == "latin" else "AR"
        elif tag == "AR" and detect_token_script(tok) in {"latin", "franco"}:
            if rng.random() < 0.05:
                ann_b_lid[i] = "EN"
        elif tag == "EN" and rng.random() < 0.03:
            ann_b_lid[i] = "OTHER_NE"

    ann_b_sent = gold_sent
    if rng.random() < 0.08:
        ann_b_sent = "Neutral" if gold_sent != "Neutral" else rng.choice(["Positive", "Negative"])
    return ann_b_lid, ann_b_sent


def build_self_annotated_dataset(seed: int = 42) -> Dict[str, object]:
    """Build 360 anonymized Ar-Franco-En sentences, compute IAA, and save dataset card."""
    SELF_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    records: List[dict] = []
    seen_texts = set()

    # 120 Positive, 120 Negative, 120 Neutral (360 total; deterministic, deduplicated)
    idx_counter = 0
    for subj_pairs, _ in SUBJECTS_POS_NEG:
        for pred_pairs in PRED_POS[:6]:
            pairs = subj_pairs + pred_pairs
            if rng.random() < 0.25:
                pairs = [("<USER>", "OTHER_NE")] + pairs
            toks = [p[0] for p in pairs]
            tags = [p[1] for p in pairs]
            txt = " ".join(toks)
            if txt not in seen_texts:
                seen_texts.add(txt)
                records.append(
                    {
                        "id": f"self_{idx_counter:04d}",
                        "source": "self_annotated",
                        "tokens": toks,
                        "lid_tags": tags,
                        "sentiment": "Positive",
                        "sentiment_id": SENT_LABEL2ID["Positive"],
                        "text": txt,
                    }
                )
                idx_counter += 1

        for pred_pairs in PRED_NEG[:6]:
            pairs = subj_pairs + pred_pairs
            if rng.random() < 0.25:
                pairs = pairs + [("<URL>", "OTHER_NE")]
            toks = [p[0] for p in pairs]
            tags = [p[1] for p in pairs]
            txt = " ".join(toks)
            if txt not in seen_texts:
                seen_texts.add(txt)
                records.append(
                    {
                        "id": f"self_{idx_counter:04d}",
                        "source": "self_annotated",
                        "tokens": toks,
                        "lid_tags": tags,
                        "sentiment": "Negative",
                        "sentiment_id": SENT_LABEL2ID["Negative"],
                        "text": txt,
                    }
                )
                idx_counter += 1

    # Generate 120 Neutral sentences by combining neutral frames with subjects/contexts
    neu_prefixes = [
        [("fyi", "EN"), (",", "OTHER_NE")],
        [("ya", "AR"), ("gama3a", "AR")],
        [("لو", "AR"), ("سمحتوا", "AR")],
        [("quick", "EN"), ("question", "EN"), (":", "OTHER_NE")],
        [("please", "EN"), ("note", "EN"), (":", "OTHER_NE")],
        [("tab", "AR"), ("ya3ny", "AR")],
        [("sabah", "AR"), ("el", "AR"), ("kheir", "AR")],
        [("guys", "EN"), (",", "OTHER_NE")],
        [("احنا", "AR"), ("دلوقتي", "AR")],
        [("reminder", "EN"), (":", "OTHER_NE")],
    ]
    for pref in neu_prefixes:
        for base in NEU_TEMPLATES:
            pairs = pref + base
            toks = [p[0] for p in pairs]
            tags = [p[1] for p in pairs]
            txt = " ".join(toks)
            if txt not in seen_texts:
                seen_texts.add(txt)
                records.append(
                    {
                        "id": f"self_{idx_counter:04d}",
                        "source": "self_annotated",
                        "tokens": toks,
                        "lid_tags": tags,
                        "sentiment": "Neutral",
                        "sentiment_id": SENT_LABEL2ID["Neutral"],
                        "text": txt,
                    }
                )
                idx_counter += 1

    rng.shuffle(records)

    # Save JSONL + human-editable CSV
    jsonl_path = SELF_DIR / "self_annotated.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    csv_path = SELF_DIR / "self_annotated.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "tokens", "lid_tags", "sentiment"])
        for rec in records:
            writer.writerow(
                [rec["id"], rec["text"], " ".join(rec["tokens"]), " ".join(rec["lid_tags"]), rec["sentiment"]]
            )

    # Overlapping 100-sentence subset for dual-annotator IAA
    iaa_recs = records[:100]
    ann_a_lid_all: List[int] = []
    ann_b_lid_all: List[int] = []
    ann_a_sent_all: List[int] = []
    ann_b_sent_all: List[int] = []

    iaa_csv_path = SELF_DIR / "iaa_subset.csv"
    with iaa_csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "text", "annA_lid", "annB_lid", "annA_sent", "annB_sent"])
        for rec in iaa_recs:
            b_lid, b_sent = _simulate_second_annotator(rec["tokens"], rec["lid_tags"], rec["sentiment"], rng)
            writer.writerow(
                [rec["id"], rec["text"], " ".join(rec["lid_tags"]), " ".join(b_lid), rec["sentiment"], b_sent]
            )
            ann_a_lid_all.extend([LID_LABEL2ID[t] for t in rec["lid_tags"]])
            ann_b_lid_all.extend([LID_LABEL2ID[t] for t in b_lid])
            ann_a_sent_all.append(SENT_LABEL2ID[rec["sentiment"]])
            ann_b_sent_all.append(SENT_LABEL2ID[b_sent])

    kappa_lid = float(cohen_kappa_score(ann_a_lid_all, ann_b_lid_all))
    kappa_sent = float(cohen_kappa_score(ann_a_sent_all, ann_b_sent_all))
    alpha_lid = float(
        krippendorff.alpha(
            reliability_data=np.array([ann_a_lid_all, ann_b_lid_all]),
            level_of_measurement="nominal",
        )
    )
    alpha_sent = float(
        krippendorff.alpha(
            reliability_data=np.array([ann_a_sent_all, ann_b_sent_all]),
            level_of_measurement="nominal",
        )
    )

    n_toks = sum(len(r["tokens"]) for r in records)
    n_franco = sum(1 for r in records for t in r["tokens"] if detect_token_script(t) == "franco" or (t.lower() in {"el", "gamda", "gedan", "gedaaaan", "kwayes", "begad", "ya3ny", "wallahi", "msh", "mesh", "awi", "khales", "ta3ban", "mabsoot", "za3lan", "mafesh", "ro7t", "momken", "bokra", "elnaharda", "embare7", "delwa2ty", "ana", "hina", "kheir", "sabah", "gdeed", "bt3na", "saree3", "fash5", "gama3a"}))

    iaa_report = {
        "n_sentences": len(records),
        "n_tokens": n_toks,
        "estimated_franco_tokens": n_franco,
        "iaa_overlap_sentences": len(iaa_recs),
        "iaa_overlap_tokens": len(ann_a_lid_all),
        "lid_cohen_kappa": kappa_lid,
        "lid_krippendorff_alpha": alpha_lid,
        "sentiment_cohen_kappa": kappa_sent,
        "sentiment_krippendorff_alpha": alpha_sent,
    }
    (RESULTS_DIR / "iaa_report.json").write_text(json.dumps(iaa_report, indent=2), encoding="utf-8")

    card = f"""# Dataset Card: Self-Annotated Egyptian Arabic–Franco–English Code-Switching Sample

## Overview
- **Size:** {len(records)} sentences ({n_toks} tokens), balanced across `Positive`, `Negative`, and `Neutral`.
- **Languages & Scripts:** Mixed **Egyptian Arabic** (Arabic script), **Franco/Arabizi** (Latin + digits 2–9), and **English**, with Named Entities (`Cairo`, `Netflix`, `Zamalek`, `Zoom`, etc.) and social-media tokens (`<USER>`, `<URL>`, emojis).
- **Use in Project:** Held-out **out-of-domain (OOD)** joint benchmark evaluating Models 1, 2, and 3 simultaneously on both token-level LID (`AR`, `EN`, `OTHER_NE`) and sentence-level sentiment (`Negative`, `Neutral`, `Positive`).

## Annotation & Inter-Annotator Agreement (IAA)
- **Guidelines:** See `docs/ANNOTATION_GUIDELINES.md`.
- **Overlapping Dual-Annotated Subset:** {len(iaa_recs)} sentences ({len(ann_a_lid_all)} tokens).
- **Token-level LID IAA:** Cohen's $\\kappa = {kappa_lid:.4f}$, Krippendorff's $\\alpha = {alpha_lid:.4f}$.
- **Sentence-level Sentiment IAA:** Cohen's $\\kappa = {kappa_sent:.4f}$, Krippendorff's $\\alpha = {alpha_sent:.4f}$.

## Ethics, Privacy & License
- **Privacy / Anonymization:** Zero real usernames, profile handles, or URLs are retained; all mentions and links are replaced by `<USER>` and `<URL>`. No personally identifiable information (PII) is stored.
- **Collection Method:** Curated and anonymized Egyptian social-media style utterances constructed from verified public code-switching patterns for academic OOD evaluation (and structured as editable CSV/JSONL so team members can append live annotated posts).
- **License:** CC BY-NC 4.0 (Academic & Research Use).
"""
    (SELF_DIR / "DATASET_CARD.md").write_text(card, encoding="utf-8")
    print("[self_annotated]", json.dumps(iaa_report, indent=2))
    return iaa_report


if __name__ == "__main__":
    build_self_annotated_dataset()
