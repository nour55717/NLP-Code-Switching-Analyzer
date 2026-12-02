"""Task-aware preprocessing for mixed Arabic, Franco/Arabizi, and English social text.

Design principle (rubric 4.2):
    Do NOT blindly strip punctuation, emojis, casing, or elongation.
    - URLs and @mentions are masked with special placeholders (<URL>, <USER>)
      to prevent vocabulary explosion while keeping syntactic slots aligned.
    - Case is preserved by default because uppercase initials help Named Entity
      (NE) recognition in English and mixed tokens.
    - Emojis and repeated punctuation/characters carry strong sentiment signal;
      optional capping preserves elongation cues without blowing up vocab.
    - Arabic orthographic normalization (alef, ya/alef-maqsura, ta-marbuta,
      tatweel, diacritics) is configurable for controlled ablations.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import List, Tuple

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
MENTION_RE = re.compile(r"^@[A-Za-z0-9_]{1,50}$")
HASHTAG_RE = re.compile(r"^#(.+)$")
ARABIC_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")
TATWEEL_CHAR = "\u0640"
ELONGATION_RE = re.compile(r"(.)\1{2,}", re.DOTALL)

ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
LATIN_CHAR_RE = re.compile(r"[A-Za-z]")
DIGIT_RE = re.compile(r"\d")


@dataclass
class PreprocessConfig:
    """Configuration flags for task-aware preprocessing and Arabic orthography."""

    mask_urls: bool = True
    mask_mentions: bool = True
    strip_hashtag_symbol: bool = False
    lowercase: bool = False  # Keep False by default to preserve NE casing cues
    cap_elongation: int = 2  # Collapse 3+ repeated chars to `cap_elongation` (0 = off)
    normalize_alef: bool = True  # أ إ آ ٱ -> ا
    normalize_alef_maqsura: bool = True  # ى -> ي
    normalize_ta_marbuta: bool = False  # ة -> ه (kept False by default; ablatable)
    remove_tatweel: bool = True  # remove ـ
    remove_diacritics: bool = True  # remove harakat


def normalize_arabic_orthography(text: str, cfg: PreprocessConfig) -> str:
    """Apply configurable Arabic orthographic normalization without touching Latin/emojis."""
    if cfg.remove_tatweel:
        text = text.replace(TATWEEL_CHAR, "")
    if cfg.remove_diacritics:
        text = ARABIC_DIACRITICS_RE.sub("", text)
    if cfg.normalize_alef:
        text = re.sub(r"[أإآٱ]", "ا", text)
    if cfg.normalize_alef_maqsura:
        text = text.replace("ى", "ي")
    if cfg.normalize_ta_marbuta:
        text = text.replace("ة", "ه")
    return text


def preprocess_token(token: str, cfg: PreprocessConfig) -> str:
    """Preprocess a single token while preserving 1-to-1 token alignment."""
    tok = unicodedata.normalize("NFKC", token.strip())
    if not tok:
        return tok

    if cfg.mask_urls and URL_RE.match(tok):
        return "<URL>"
    if cfg.mask_mentions and MENTION_RE.match(tok):
        return "<USER>"
    if cfg.strip_hashtag_symbol:
        m = HASHTAG_RE.match(tok)
        if m and m.group(1):
            tok = m.group(1)

    tok = normalize_arabic_orthography(tok, cfg)

    if cfg.cap_elongation and cfg.cap_elongation > 0:
        # Preserve sentiment elongation cue (e.g., "gedaaaan" -> "gedaan", "!!!!" -> "!!")
        # while avoiding unbounded vocabulary sparsity.
        cap = cfg.cap_elongation
        tok = ELONGATION_RE.sub(lambda m: m.group(1) * cap, tok)

    if cfg.lowercase:
        tok = tok.lower()

    return tok


def preprocess_tokens(tokens: List[str], cfg: PreprocessConfig | None = None) -> List[str]:
    """Preprocess a token sequence with strict 1-to-1 length preservation."""
    cfg = cfg or PreprocessConfig()
    return [preprocess_token(t, cfg) for t in tokens]


def simple_social_tokenize(text: str) -> List[str]:
    """Whitespace + punctuation-aware tokenizer for raw social-media sentences.

    Keeps URLs, @mentions, #hashtags, Franco words with embedded digits (e.g. 3ayez),
    and Arabic words intact, while separating leading/trailing punctuation and emojis.
    """
    text = unicodedata.normalize("NFKC", text.strip())
    if not text:
        return []
    pattern = re.compile(
        r"https?://\S+|www\.\S+"
        r"|@[A-Za-z0-9_]+"
        r"|#[A-Za-z0-9_\u0600-\u06FF]+"
        r"|[A-Za-z0-9]+(?:['’][A-Za-z0-9]+)*"
        r"|[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+"
        r"|[^\s]",
        re.UNICODE,
    )
    return pattern.findall(text)


def detect_token_script(token: str) -> str:
    """Classify a token's surface script for EDA and error analysis.

    Returns one of: 'arabic', 'franco', 'latin', 'digit', 'punct_other'.
    """
    if not token or token in {"<URL>", "<USER>", "<NUM>"}:
        return "punct_other"
    has_ar = bool(ARABIC_CHAR_RE.search(token))
    has_lat = bool(LATIN_CHAR_RE.search(token))
    has_dig = bool(DIGIT_RE.search(token))

    if has_ar and not has_lat:
        return "arabic"
    if has_lat and has_dig:
        return "franco"
    if has_lat:
        return "latin"
    if has_dig:
        return "digit"
    return "punct_other"


def has_elongation(token: str) -> bool:
    """Return True if token contains 3+ consecutive identical characters."""
    return bool(ELONGATION_RE.search(token))


def preprocess_sentence(
    text: str, cfg: PreprocessConfig | None = None
) -> Tuple[List[str], str]:
    """Tokenize and preprocess a raw sentence, returning (tokens, joined_text)."""
    cfg = cfg or PreprocessConfig()
    raw_tokens = simple_social_tokenize(text)
    proc_tokens = preprocess_tokens(raw_tokens, cfg)
    return proc_tokens, " ".join(proc_tokens)
