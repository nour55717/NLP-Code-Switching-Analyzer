"""Unified dataset loaders, cleaners, and deterministic split builders.

Handles:
1. LinCE lid_msaea (CodeMixBench mirror) -> MSA vs Egyptian Arabic LID + unified (AR/EN/OTHER_NE)
2. BAEC (Bangor Arabic-English Code-Switching corpus) -> Arabic + English LID (AR/EN/OTHER_NE)
3. LinCE lid_hineng & lid_spaeng (CodeMixBench mirrors) -> Zero-shot transfer (LANG_A/LANG_B/OTHER_NE)
4. ArSAS (Arabic Speech-Act and Sentiment) -> 3-class Sentiment (Negative, Neutral, Positive)
5. ASTD (Egyptian Arabic Sentiment Tweets) -> optional comparison sentiment set
6. Arabizi_Transliteration -> gold Arabizi -> Arabic pairs for normalizer eval & lexicon building
"""

from __future__ import annotations

import ast
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from lxml import etree as ET
import pandas as pd
from sklearn.model_selection import train_test_split

from src.preprocessing.cleaner import simple_social_tokenize

ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"

# Unified 3-class LID tag schema required by Option 1
LID_LABELS = ["AR", "EN", "OTHER_NE"]
LID_LABEL2ID = {lbl: idx for idx, lbl in enumerate(LID_LABELS)}
LID_ID2LABEL = {idx: lbl for idx, lbl in enumerate(LID_LABELS)}

# Zero-shot transfer structural schema (Matrix L1, Embedded L2, Other/NE)
ZERO_SHOT_LABELS = ["LANG_A", "LANG_B", "OTHER_NE"]
ZERO_SHOT_LABEL2ID = {lbl: idx for idx, lbl in enumerate(ZERO_SHOT_LABELS)}

# 3-class Sentiment schema
SENT_LABELS = ["Negative", "Neutral", "Positive"]
SENT_LABEL2ID = {lbl: idx for idx, lbl in enumerate(SENT_LABELS)}
SENT_ID2LABEL = {idx: lbl for idx, lbl in enumerate(SENT_LABELS)}

BAEC_AR_TAGS = {
    "MSA", "Egyptian", "Saudi", "Hadith", "Quran", "Poem", "Dialect",
    "Gulf", "Levantine", "Arabic", "Ar", "MSA_Dialect", "Other_Arabic",
    "Egy", "Eygptian", "Egypt", "Eypt", "Saud", "DA", "AE",
}
BAEC_EN_TAGS = {"English", "ENglish", "En", "Eng", "TEng", "TEnd", "MAE"}
BAEC_OTHER_TAGS = {
    "no.E", "no.A", "on.E", "PostCode", "URL", "Email", "email",
    "date", "time", "hashtag", "A.hashtag", "A.hshtag", "E.hashtag",
    "Symbol", "Other", "NE", "MISC",
}


@dataclass
class CleaningReport:
    """Audit log of raw vs clean rows and detected issues for Phase 1 EDA."""

    dataset_name: str
    raw_rows: int
    missing_or_empty: int
    malformed_rows: int
    duplicate_rows: int
    clean_rows: int
    notes: str = ""


def _map_msaea_tag(raw_tag: str) -> str:
    t = raw_tag.strip().lower()
    if t in {"lang1", "lang2"}:
        return "AR"
    return "OTHER_NE"


def load_lince_csv(
    csv_path: Path,
    pair_type: str = "msaea",
) -> Tuple[List[dict], CleaningReport]:
    """Load CodeMixBench LinCE CSV (lid_msaea / lid_hineng / lid_spaeng) with full audit."""
    records: List[dict] = []
    seen_texts = set()
    raw_rows = 0
    missing = 0
    malformed = 0
    duplicates = 0

    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_rows += 1
            try:
                tokens = ast.literal_eval(row["tokens"])
                raw_tags = ast.literal_eval(row["answer"])
            except Exception:
                malformed += 1
                continue

            if not isinstance(tokens, list) or not isinstance(raw_tags, list):
                malformed += 1
                continue
            if len(tokens) == 0 or len(tokens) != len(raw_tags):
                malformed += 1
                continue
            if any(not str(t).strip() for t in tokens):
                missing += 1
                continue

            text_key = " ".join(str(t).strip() for t in tokens)
            if text_key in seen_texts:
                duplicates += 1
                continue
            seen_texts.add(text_key)

            if pair_type == "msaea":
                unified = [_map_msaea_tag(t) for t in raw_tags]
                zs_tags = ["LANG_A" if t in {"lang1", "lang2"} else "OTHER_NE" for t in raw_tags]
            else:
                # For Hin-En / Spa-En in LinCE/CodeMixBench: lang1=English, lang2=Hindi/Spanish
                unified = [
                    "EN" if t == "lang1" else ("AR" if t == "lang2" else "OTHER_NE")
                    for t in raw_tags
                ]
                zs_tags = [
                    "LANG_B" if t == "lang1" else ("LANG_A" if t == "lang2" else "OTHER_NE")
                    for t in raw_tags
                ]

            records.append(
                {
                    "id": f"{pair_type}_{row.get('index', raw_rows)}",
                    "source": f"lince_{pair_type}",
                    "tokens": [str(t) for t in tokens],
                    "raw_tags": [str(t) for t in raw_tags],
                    "lid_tags": unified,
                    "zs_tags": zs_tags,
                    "text": text_key,
                }
            )

    report = CleaningReport(
        dataset_name=f"lince_{pair_type}",
        raw_rows=raw_rows,
        missing_or_empty=missing,
        malformed_rows=malformed,
        duplicate_rows=duplicates,
        clean_rows=len(records),
        notes="Checked token-label length alignment, empty tokens, and exact duplicates.",
    )
    return records, report


def _baec_tag_to_lid(tag_name: str, token: str) -> str:
    if tag_name in BAEC_EN_TAGS:
        return "EN"
    if tag_name in BAEC_AR_TAGS:
        return "AR"
    if tag_name in BAEC_OTHER_TAGS:
        return "OTHER_NE"
    # Fallback heuristic for any rare XML tag
    if re.search(r"[\u0600-\u06FF]", token):
        return "AR"
    if re.search(r"[A-Za-z]", token) and not re.match(r"^\d+$", token):
        return "EN"
    return "OTHER_NE"


def load_baec_xml(xml_path: Path) -> Tuple[List[dict], CleaningReport]:
    """Parse TaghreedT/BAEC AEC.xml into sentence-level token + LID records."""
    raw_bytes = xml_path.read_bytes()
    raw_text = raw_bytes.decode("utf-8", errors="replace")
    # Escape stray '&' and literal '<%' / '< ' fragments in social posts before XML parsing
    safe_xml = re.sub(r"&(?!amp;|lt;|gt;|quot;|apos;)", "&amp;", raw_text)
    safe_xml = safe_xml.replace("<%", "&lt;%")
    parser = ET.XMLParser(recover=True, encoding="utf-8")
    root = ET.fromstring(safe_xml.encode("utf-8"), parser=parser)
    xml_error_count = len(parser.error_log)

    records: List[dict] = []
    seen = set()
    raw_examples = 0
    missing = 0
    malformed = 0
    duplicates = 0
    unexpected_tags = set()

    for ex in root.findall(".//example"):
        raw_examples += 1
        text_node = ex.find("text")
        if text_node is None:
            malformed += 1
            continue

        # Collect (chunk_text, tag_name) pairs in document order, splitting into lines/sentences
        chunks: List[Tuple[str, str]] = []
        if text_node.text:
            chunks.append((text_node.text, "OTHER"))
        for child in text_node:
            tag = child.tag
            if tag not in BAEC_AR_TAGS and tag not in BAEC_EN_TAGS and tag not in BAEC_OTHER_TAGS:
                unexpected_tags.add(tag)
            if child.text:
                chunks.append((child.text, tag))
            if child.tail:
                chunks.append((child.tail, "OTHER"))

        # Split example into manageable sentence units on newlines / strong punctuation
        curr_tokens: List[str] = []
        curr_tags: List[str] = []
        curr_raw: List[str] = []

        def flush_sentence(ex_id: str, seg_idx: int) -> None:
            nonlocal duplicates, missing
            if not curr_tokens:
                return
            # Trim overly long social-media posts into <= 80-token chunks for sequence models
            for start in range(0, len(curr_tokens), 80):
                sub_toks = curr_tokens[start : start + 80]
                sub_tags = curr_tags[start : start + 80]
                sub_raw = curr_raw[start : start + 80]
                if len(sub_toks) < 2:
                    continue
                key = " ".join(sub_toks)
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                records.append(
                    {
                        "id": f"baec_{ex_id}_{seg_idx}_{start}",
                        "source": "baec",
                        "tokens": sub_toks,
                        "raw_tags": sub_raw,
                        "lid_tags": sub_tags,
                        "zs_tags": [
                            "LANG_A" if t == "AR" else ("LANG_B" if t == "EN" else "OTHER_NE")
                            for t in sub_tags
                        ],
                        "text": key,
                    }
                )

        seg_idx = 0
        ex_id = ex.attrib.get("id", str(raw_examples))
        for chunk_txt, tag in chunks:
            parts = chunk_txt.splitlines(keepends=True)
            for part in parts:
                toks = simple_social_tokenize(part)
                for tok in toks:
                    lid = _baec_tag_to_lid(tag, tok)
                    if tag == "OTHER":
                        # Plain untagged punctuation/text outside XML tags
                        if re.search(r"[\u0600-\u06FF]", tok):
                            lid = "AR"
                        else:
                            lid = "OTHER_NE"
                    curr_tokens.append(tok)
                    curr_tags.append(lid)
                    curr_raw.append(tag)
                if part.endswith("\n") and len(curr_tokens) >= 4:
                    flush_sentence(ex_id, seg_idx)
                    seg_idx += 1
                    curr_tokens, curr_tags, curr_raw = [], [], []
        if curr_tokens:
            flush_sentence(ex_id, seg_idx)
        elif seg_idx == 0:
            missing += 1

    report = CleaningReport(
        dataset_name="baec",
        raw_rows=raw_examples,
        missing_or_empty=missing,
        malformed_rows=malformed + xml_error_count,
        duplicate_rows=duplicates,
        clean_rows=len(records),
        notes=f"Split {raw_examples} Facebook posts into <=80-token sentences; xml_recover_warnings={xml_error_count}; unexpected XML tags={sorted(unexpected_tags)}.",
    )
    return records, report


def load_arsas(parquet_path: Path, drop_mixed: bool = True) -> Tuple[List[dict], CleaningReport]:
    """Load arbml/ArSAS parquet and audit duplicates, missing values, and label distribution."""
    df = pd.read_parquet(parquet_path)
    raw_rows = len(df)
    id2name = {0: "Negative", 1: "Neutral", 2: "Positive", 3: "Mixed"}

    records: List[dict] = []
    seen = set()
    missing = 0
    malformed = 0
    duplicates = 0
    mixed_dropped = 0

    for idx, row in df.iterrows():
        text = str(row.get("Tweet_text", "") or "").strip()
        if not text:
            missing += 1
            continue
        lbl_raw = row.get("label")
        if lbl_raw not in id2name:
            malformed += 1
            continue
        lbl_name = id2name[int(lbl_raw)]
        if drop_mixed and lbl_name == "Mixed":
            mixed_dropped += 1
            continue
        if text in seen:
            duplicates += 1
            continue
        seen.add(text)
        toks = simple_social_tokenize(text)
        if not toks:
            missing += 1
            continue
        records.append(
            {
                "id": f"arsas_{row.get('#Tweet_ID', idx)}",
                "source": "arsas",
                "text": text,
                "tokens": toks,
                "sentiment": lbl_name,
                "sentiment_id": SENT_LABEL2ID[lbl_name],
                "speech_act": str(row.get("Speech_act_label", "")),
            }
        )

    report = CleaningReport(
        dataset_name="arsas",
        raw_rows=raw_rows,
        missing_or_empty=missing,
        malformed_rows=malformed,
        duplicate_rows=duplicates,
        clean_rows=len(records),
        notes=f"Dropped Mixed class rows={mixed_dropped} to standardize 3-class sentiment (Negative/Neutral/Positive).",
    )
    return records, report


def load_astd(parquet_path: Path) -> Tuple[List[dict], CleaningReport]:
    """Load arbml/ASTD parquet (mapped to 3-class Pos/Neg/Neu; Objective merged/dropped)."""
    df = pd.read_parquet(parquet_path)
    raw_rows = len(df)
    # 0: Neutral, 1: Objective, 2: Positive, 3: Negative
    map_3 = {0: "Neutral", 2: "Positive", 3: "Negative"}

    records: List[dict] = []
    seen = set()
    missing = 0
    duplicates = 0
    obj_dropped = 0

    for idx, row in df.iterrows():
        text = str(row.get("tweet", "") or "").strip()
        if not text:
            missing += 1
            continue
        lbl_raw = int(row["label"])
        if lbl_raw not in map_3:
            obj_dropped += 1
            continue
        if text in seen:
            duplicates += 1
            continue
        seen.add(text)
        toks = simple_social_tokenize(text)
        if not toks:
            missing += 1
            continue
        lbl_name = map_3[lbl_raw]
        records.append(
            {
                "id": f"astd_{idx}",
                "source": "astd",
                "text": text,
                "tokens": toks,
                "sentiment": lbl_name,
                "sentiment_id": SENT_LABEL2ID[lbl_name],
            }
        )

    report = CleaningReport(
        dataset_name="astd",
        raw_rows=raw_rows,
        missing_or_empty=missing,
        malformed_rows=0,
        duplicate_rows=duplicates,
        clean_rows=len(records),
        notes=f"Dropped Objective class rows={obj_dropped} for 3-class alignment.",
    )
    return records, report


def load_arabizi_pairs(parquet_path: Path) -> Tuple[pd.DataFrame, CleaningReport]:
    """Load arbml/Arabizi_Transliteration gold word pairs."""
    df = pd.read_parquet(parquet_path)
    raw_rows = len(df)
    df = df.dropna(subset=["Arabize", "Arabic"]).copy()
    missing = raw_rows - len(df)
    df["Arabize"] = df["Arabize"].astype(str).str.strip()
    df["Arabic"] = df["Arabic"].astype(str).str.strip()
    df = df[(df["Arabize"] != "") & (df["Arabic"] != "")]
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["Arabize", "Arabic"]).reset_index(drop=True)
    duplicates = before_dedup - len(df)

    report = CleaningReport(
        dataset_name="arabizi_transliteration",
        raw_rows=raw_rows,
        missing_or_empty=missing,
        malformed_rows=0,
        duplicate_rows=duplicates,
        clean_rows=len(df),
        notes="Gold Arabizi->Arabic word pairs; split 80/10/10 for train lexicon vs dev/test eval.",
    )
    return df, report


def _save_jsonl(records: List[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def load_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_all_processed_splits(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
    seed: int = 42,
) -> Dict[str, dict]:
    """Clean all datasets, build stratified train/dev/test splits, and save to data/processed/."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports: List[CleaningReport] = []

    # 1. LID: combine LinCE lid_msaea + BAEC for unified (AR, EN, OTHER_NE)
    msaea_recs, rep_msaea = load_lince_csv(raw_dir / "lince_lid_msaea.csv", pair_type="msaea")
    baec_recs, rep_baec = load_baec_xml(raw_dir / "baec_aec.xml")
    reports.extend([rep_msaea, rep_baec])

    # Split each LID source 70/15/15 so both dev and test have balanced MSA-EA and Ar-En coverage
    msaea_tr, msaea_tmp = train_test_split(msaea_recs, test_size=0.30, random_state=seed)
    msaea_dv, msaea_te = train_test_split(msaea_tmp, test_size=0.50, random_state=seed)

    baec_tr, baec_tmp = train_test_split(baec_recs, test_size=0.30, random_state=seed)
    baec_dv, baec_te = train_test_split(baec_tmp, test_size=0.50, random_state=seed)

    lid_train = msaea_tr + baec_tr
    lid_dev = msaea_dv + baec_dv
    lid_test = msaea_te + baec_te

    _save_jsonl(lid_train, processed_dir / "lid_train.jsonl")
    _save_jsonl(lid_dev, processed_dir / "lid_dev.jsonl")
    _save_jsonl(lid_test, processed_dir / "lid_test.jsonl")

    # Save zero-shot evaluation sets (Hin-En and Spa-En)
    hin_recs, rep_hin = load_lince_csv(raw_dir / "lince_lid_hineng.csv", pair_type="hineng")
    spa_recs, rep_spa = load_lince_csv(raw_dir / "lince_lid_spaeng.csv", pair_type="spaeng")
    reports.extend([rep_hin, rep_spa])
    _save_jsonl(hin_recs, processed_dir / "zs_hineng.jsonl")
    _save_jsonl(spa_recs, processed_dir / "zs_spaeng.jsonl")

    # 2. Sentiment: ArSAS (stratified 75/12.5/12.5 split)
    arsas_recs, rep_arsas = load_arsas(raw_dir / "arsas_train.parquet", drop_mixed=True)
    astd_recs, rep_astd = load_astd(raw_dir / "astd_train.parquet")
    reports.extend([rep_arsas, rep_astd])

    y_arsas = [r["sentiment_id"] for r in arsas_recs]
    sent_tr, sent_tmp, _, y_tmp = train_test_split(
        arsas_recs, y_arsas, test_size=0.25, stratify=y_arsas, random_state=seed
    )
    sent_dv, sent_te = train_test_split(
        sent_tmp, test_size=0.50, stratify=y_tmp, random_state=seed
    )
    _save_jsonl(sent_tr, processed_dir / "sent_train.jsonl")
    _save_jsonl(sent_dv, processed_dir / "sent_dev.jsonl")
    _save_jsonl(sent_te, processed_dir / "sent_test.jsonl")
    _save_jsonl(astd_recs, processed_dir / "astd_all.jsonl")

    # 3. Arabizi Transliteration gold pairs -> train lexicon (80%) + dev (10%) + test (10%)
    az_df, rep_az = load_arabizi_pairs(raw_dir / "arabizi_transliteration.parquet")
    reports.append(rep_az)

    az_tr, az_tmp = train_test_split(az_df, test_size=0.20, random_state=seed)
    az_dv, az_te = train_test_split(az_tmp, test_size=0.50, random_state=seed)
    az_tr.to_csv(processed_dir / "arabizi_train.csv", index=False)
    az_dv.to_csv(processed_dir / "arabizi_dev.csv", index=False)
    az_te.to_csv(processed_dir / "arabizi_test.csv", index=False)

    # Build majority-vote Arabizi -> Arabic lexicon strictly from training pairs
    lexicon: Dict[str, str] = {}
    grouped = az_tr.groupby(az_tr["Arabize"].str.lower())["Arabic"].agg(lambda s: s.value_counts().index[0])
    for k, v in grouped.items():
        if re.search(r"[a-z]", str(k)) and re.search(r"[\u0600-\u06FF]", str(v)):
            lexicon[str(k)] = str(v)
    (processed_dir / "arabizi_lexicon.json").write_text(
        json.dumps(lexicon, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    summary = {
        "cleaning_reports": [r.__dict__ for r in reports],
        "splits": {
            "lid_train": len(lid_train),
            "lid_dev": len(lid_dev),
            "lid_test": len(lid_test),
            "sent_train": len(sent_tr),
            "sent_dev": len(sent_dv),
            "sent_test": len(sent_te),
            "arabizi_train": len(az_tr),
            "arabizi_dev": len(az_dv),
            "arabizi_test": len(az_te),
            "arabizi_lexicon_entries": len(lexicon),
            "zs_hineng": len(hin_recs),
            "zs_spaeng": len(spa_recs),
        },
    }
    (processed_dir / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
