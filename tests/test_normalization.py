"""Unit tests for task-aware preprocessing and Franco/Arabizi normalization."""

from src.normalization.arabizi import (
    ArabiziNormalizer,
    collapse_elongation,
    rule_based_transliterate,
)
from src.preprocessing.cleaner import (
    PreprocessConfig,
    detect_token_script,
    preprocess_sentence,
    preprocess_tokens,
)


def test_preprocess_preserves_alignment_and_sentiment_cues():
    tokens = ["@User123", "Check", "https://example.com", "gedaaaan", "!!!", "😍"]
    cfg = PreprocessConfig(mask_urls=True, mask_mentions=True, cap_elongation=2, lowercase=False)
    out = preprocess_tokens(tokens, cfg)
    assert len(out) == len(tokens)
    assert out[0] == "<USER>"
    assert out[1] == "Check"  # Case preserved for NE cues
    assert out[2] == "<URL>"
    assert out[3] == "gedaan"
    assert out[4] == "!!"
    assert out[5] == "😍"


def test_arabic_orthography_toggle():
    toks = ["أهلاً", "إلى", "مصرى", "مــــمتاز"]
    cfg_on = PreprocessConfig(
        normalize_alef=True, normalize_alef_maqsura=True, remove_tatweel=True, remove_diacritics=True
    )
    cfg_off = PreprocessConfig(
        normalize_alef=False, normalize_alef_maqsura=False, remove_tatweel=False, remove_diacritics=False
    )
    out_on = preprocess_tokens(toks, cfg_on)
    out_off = preprocess_tokens(toks, cfg_off)
    assert out_on == ["اهلا", "الي", "مصري", "ممتاز"]
    assert out_off[0] == "أهلاً"


def test_franco_normalizer_alignment_and_english_guard():
    norm = ArabiziNormalizer()
    tokens = ["el", "movie", "كانت", "gamda", "gedaaaan", "3ayez", "7aga", "2024"]
    out, infos = norm.normalize_tokens(tokens)
    assert len(out) == len(tokens)
    assert out[0] == "ال"
    assert out[1] == "movie"  # English word must NOT be transliterated
    assert out[2] == "كانت"
    assert out[3] == "جامده"
    assert out[4] == "جدا"
    assert infos[4].is_elongated is True
    assert out[5] == "عايز"
    assert out[6] == "حاجه"
    assert out[7] == "2024"  # Pure number must stay untouched


def test_rule_based_transliteration_digraphs():
    res = rule_based_transliterate("5alas")
    assert "خ" in res
    res2 = rule_based_transliterate("shokran")
    assert res2.startswith("ش")
    collapsed, flag = collapse_elongation("gedaaaan")
    assert collapsed == "gedan" and flag is True


def test_script_detection():
    assert detect_token_script("كانت") == "arabic"
    assert detect_token_script("3ayez") == "franco"
    assert detect_token_script("movie") == "latin"
    assert detect_token_script("2025") == "digit"
    toks, joined = preprocess_sentence("el movie كانت gamda!!")
    assert len(toks) >= 5 and "gamda" in joined
