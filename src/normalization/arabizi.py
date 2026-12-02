"""Franco / Arabizi and Egyptian dialect normalization module.

Implements:
1. Context-aware Franco/Arabizi detection (e.g., "3ayez", "7aga", "gamda",
   "gedaaaan", vs. pure numbers "2024" or English words like "movie").
2. Verified core Egyptian Franco->Arabic lexicon + optional training-derived
   lexicon loaded from data/processed/arabizi_lexicon.json.
3. Dialect spelling canonicalization (e.g., "كدة" -> "كده", "علشان" -> "عشان").
4. Rule-based transliteration fallback with:
   - Apostrophe/prime digraphs (3'->غ, 7'->خ, 6'->ظ, 9'->ص, 2'->ئ)
   - Consonant digraphs (sh->ش, kh->خ, gh->غ, th->ث, ch->تش, dh->ذ, ph->ف)
   - Context-aware numerals-as-letters (3->ع, 7->ح, 5->خ, 2->ء/ا, 8->غ, 9->ق, 6->ط, 4->ش)
   - Vowel & elongation handling (aa->ا, ee/ei/ie->ي, oo/ou->و)
5. Optional nearest-lexicon-candidate ranker (difflib + phonetic-skeleton
   similarity) that improves over the rule baseline when a word has minor
   spelling variants (e.g., "3ayza" / "3ayez", "gedaaan" / "gedan").
6. Strict 1-to-1 token alignment preservation so token-level LID tags stay valid.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Core manually verified Egyptian Franco/Arabizi -> Arabic script lexicon.
# Note: high-frequency function words and evaluative sentiment words are included
# so they are never misclassified as English or left unnormalized.
CORE_FRANCO_LEXICON: Dict[str, str] = {
    "3ayez": "عايز",
    "3ayza": "عايزه",
    "3ayzeen": "عايزين",
    "7aga": "حاجه",
    "7agat": "حاجات",
    "gamda": "جامده",
    "gamed": "جامد",
    "gedan": "جدا",
    "gdn": "جدا",
    "keda": "كده",
    "kda": "كده",
    "mesh": "مش",
    "msh": "مش",
    "eh": "ايه",
    "eih": "ايه",
    "leeh": "ليه",
    "leh": "ليه",
    "enta": "انت",
    "enti": "انتي",
    "ana": "انا",
    "e7na": "احنا",
    "homma": "هم",
    "homa": "هم",
    "howa": "هو",
    "heya": "هي",
    "fe": "في",
    "f": "في",
    "3ala": "على",
    "3la": "على",
    "men": "من",
    "mn": "من",
    "ma3a": "مع",
    "m3a": "مع",
    "bas": "بس",
    "bs": "بس",
    "awi": "اوي",
    "awii": "اوي",
    "awy": "اوي",
    "kwayes": "كويس",
    "kwayesa": "كويسه",
    "kwys": "كويس",
    "we7esh": "وحش",
    "w7sh": "وحش",
    "we7sha": "وحشه",
    "sa7": "صح",
    "ghalat": "غلط",
    "3alat": "غلط",
    "mabsoot": "مبسوط",
    "mabsoota": "مبسوطه",
    "za3lan": "زعلان",
    "za3lana": "زعلانه",
    "mohem": "مهم",
    "ya3ny": "يعني",
    "y3ny": "يعني",
    "yalla": "يلا",
    "tab": "طب",
    "tayeb": "طيب",
    "khalas": "خلاص",
    "5alas": "خلاص",
    "5ls": "خلاص",
    "wallahi": "والله",
    "wllh": "والله",
    "el": "ال",
    "el7": "الحمدلله",
    "el7amdulillah": "الحمدلله",
    "el7amdullah": "الحمدلله",
    "inshallah": "ان شاء الله",
    "insha2allah": "ان شاء الله",
    "mashallah": "ما شاء الله",
    "shokran": "شكرا",
    "3afwan": "عفوا",
    "habibi": "حبيبي",
    "7abibi": "حبيبي",
    "7abibty": "حبيبتي",
    "sa7bi": "صاحبي",
    "sa7by": "صاحبي",
    "saba7": "صباح",
    "masa2": "مساء",
    "elneil": "النيل",
    "masr": "مصر",
    "masry": "مصري",
    "3arabi": "عربي",
    "3araby": "عربي",
    "fash5": "فشخ",
    "ra2e3": "رائع",
    "faze3": "فظيع",
    "faze3a": "فظيعه",
    "zay": "زي",
    "zy": "زي",
    "3ashan": "عشان",
    "3shan": "عشان",
    "3alashan": "علشان",
    "ezzay": "ازاي",
    "ezay": "ازاي",
    "ezayak": "ازيك",
    "ezayek": "ازيك",
    "mafesh": "مفيش",
    "mafeesh": "مفيش",
    "mfeesh": "مفيش",
    "lazem": "لازم",
    "lzm": "لازم",
    "momken": "ممكن",
    "mmkn": "ممكن",
    "akid": "اكيد",
    "akeed": "اكيد",
    "begad": "بجد",
    "bgd": "بجد",
    "ta3ban": "تعبان",
    "ta3bana": "تعبانه",
    "far7an": "فرحان",
    "far7ana": "فرحانه",
    "so2al": "سؤال",
    "gawab": "جواب",
    "kalam": "كلام",
    "klam": "كلام",
    "kol": "كل",
    "kolo": "كله",
    "wa7ed": "واحد",
    "wa7da": "واحده",
    "etnen": "اتنين",
    "talata": "تلاته",
    "tany": "تاني",
    "tani": "تاني",
    "awel": "اول",
    "a5er": "اخر",
    "naharda": "النهارده",
    "elnaharda": "النهارده",
    "bokra": "بكره",
    "embare7": "امبارح",
    "delwa2ty": "دلوقتي",
    "dlw2ty": "دلوقتي",
    "dlwaty": "دلوقتي",
    "ba3d": "بعد",
    "abl": "قبل",
    "fo2": "فوق",
    "ta7t": "تحت",
    "gowa": "جوه",
    "bara": "بره",
    "ma3lesh": "معلش",
    "m3lsh": "معلش",
    "bardo": "برضو",
    "brdo": "برضو",
    "bardu": "برضو",
    "lelsa": "لسه",
    "lessa": "لسه",
    "lssa": "لسه",
    "feen": "فين",
    "fen": "فين",
    "meen": "مين",
    "min": "مين",
    "imta": "امتى",
    "emta": "امتى",
    "da": "ده",
    "di": "دي",
    "dy": "دي",
    "dol": "دول",
    "elly": "اللي",
    "elli": "اللي",
    "eli": "اللي",
    "ely": "اللي",
    "ya": "يا",
    "w": "و",
    "aw": "او",
    "wala": "ولا",
    "la2": "لا",
    "la": "لا",
    "aywa": "ايوه",
    "ah": "اه",
    "tamam": "تمام",
    "tmm": "تمام",
    "helw": "حلو",
    "7elw": "حلو",
    "7elwa": "حلوه",
    "helwa": "حلوه",
    "gamil": "جميل",
    "gamila": "جميله",
    "gamed": "جامد",
    "mot2aked": "متأكد",
    "shukran": "شكرا",
    "aslan": "اصلا",
    "asln": "اصلا",
    "tab3an": "طبعا",
    "tb3n": "طبعا",
    "mish": "مش",
    "kont": "كنت",
    "kan": "كان",
    "kanet": "كانت",
    "yeb2a": "يبقى",
    "yb2a": "يبقى",
    "ba2a": "بقى",
    "b2a": "بقى",
    "ro7t": "روحت",
    "ra7": "راح",
    "gey": "جاي",
    "geet": "جيت",
    "shoft": "شوفت",
    "shof": "شوف",
    "shoof": "شوف",
    "esma3": "اسمع",
    "2ol": "قول",
    "2ool": "قول",
    "oool": "قول",
    "a3mel": "اعمل",
    "3amel": "عامل",
    "3amla": "عامله",
    "3amlin": "عاملين",
    "fehem": "فهم",
    "fahem": "فاهم",
    "fahma": "فاهمه",
    "3aref": "عارف",
    "3arfa": "عارفه",
    "ba7eb": "بحب",
    "ba7ebak": "بحبك",
    "ba7ebek": "بحبك",
    "a7la": "احلى",
    "agmad": "اجمد",
    "akbar": "اكبر",
    "asghar": "اصغر",
    "kteer": "كتير",
    "ktir": "كتير",
    "shwaya": "شويه",
    "shwya": "شويه",
    "kaman": "كمان",
    "kman": "كمان",
    "bardak": "برضك",
    "hagib": "هجيب",
    "hageeb": "هجيب",
    "haroo7": "هروح",
    "haro7": "هروح",
}

# Egyptian dialect Arabic-script spelling variants -> canonical Egyptian Arabic form.
DIALECT_VARIANT_MAP: Dict[str, str] = {
    "كدة": "كده",
    "جامدة": "جامده",
    "حاجة": "حاجه",
    "عايزة": "عايزه",
    "علشان": "عشان",
    "مافيش": "مفيش",
    "مفييش": "مفيش",
    "ازاى": "ازاي",
    "اى": "اي",
    "اوى": "اوي",
    "اووي": "اوي",
    "اللى": "اللي",
    "الى": "اللي",
    "دى": "دي",
    "دهه": "ده",
    "برضه": "برضو",
    "لأ": "لا",
    "لاا": "لا",
    "أوى": "اوي",
    "جداا": "جدا",
    "أيوة": "ايوه",
    "ايوا": "ايوه",
    "انشاءالله": "ان شاء الله",
    "ماشاءالله": "ما شاء الله",
    "والنبى": "والنبي",
    "يعنى": "يعني",
    "فى": "في",
    "على": "على",
    "علي": "على",
    "معايا": "معايا",
    "تاني": "تاني",
    "تانى": "تاني",
}

# Minimal English stopword/common-word guard so English tokens like "movie",
# "good", "time", "happy" are NOT accidentally transliterated by rule fallback.
COMMON_ENGLISH_GUARD = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "i", "you", "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",
    "my", "your", "his", "its", "our", "their", "this", "that", "these", "those",
    "and", "or", "but", "if", "so", "for", "of", "in", "on", "at", "to", "from",
    "with", "by", "about", "as", "into", "like", "through", "after", "over",
    "movie", "movies", "film", "good", "bad", "great", "best", "worst", "nice",
    "love", "hate", "happy", "sad", "cool", "amazing", "awesome", "boring",
    "very", "really", "so", "too", "much", "more", "most", "just", "only",
    "not", "no", "yes", "ok", "okay", "please", "thanks", "thank", "sorry",
    "hello", "hi", "hey", "bye", "today", "tomorrow", "yesterday", "now", "here",
    "there", "what", "when", "where", "why", "how", "who", "which", "all",
    "some", "any", "one", "two", "time", "day", "night", "work", "home", "school",
    "university", "exam", "project", "code", "model", "data", "app", "video",
    "music", "song", "game", "play", "watch", "read", "write", "go", "going",
    "come", "coming", "make", "made", "do", "did", "done", "have", "has", "had",
    "can", "could", "will", "would", "should", "may", "might", "must",
    "feel", "feeling", "think", "know", "want", "need", "see", "look", "get", "got",
    "life", "world", "people", "friend", "friends", "family", "man", "woman",
    "really", "actually", "literally", "seriously", "super", "pretty", "fun",
    "funny", "weird", "crazy", "hard", "easy", "fast", "slow", "new", "old",
    "first", "last", "next", "same", "different", "real", "true", "false",
    "right", "wrong", "well", "better", "still", "always", "never", "sometimes",
    "because", "while", "before", "until", "since", "though", "even", "also",
    "check", "update", "post", "tweet", "comment", "share", "live", "online",
    "phone", "laptop", "coffee", "food", "weekend", "morning", "evening",
}

FRANCO_DIGIT_RE = re.compile(r"[23456789]")
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF]")
PURE_NUMBER_RE = re.compile(r"^\d+([.,:/-]\d+)*$")
ELONGATION_REPEAT_RE = re.compile(r"(.)\1{2,}", re.IGNORECASE)

# Ordered digraph rules (longest match first) -> Arabic script
DIGRAPH_RULES: List[Tuple[str, str]] = [
    ("3'", "غ"),
    ("'3", "غ"),
    ("7'", "خ"),
    ("'7", "خ"),
    ("6'", "ظ"),
    ("'6", "ظ"),
    ("9'", "ص"),
    ("'9", "ص"),
    ("2'", "ئ"),
    ("sh", "ش"),
    ("ch", "ش"),
    ("kh", "خ"),
    ("gh", "غ"),
    ("th", "ث"),
    ("dh", "ذ"),
    ("ph", "ف"),
    ("zh", "ظ"),
    ("oo", "و"),
    ("ou", "و"),
    ("ee", "ي"),
    ("ei", "ي"),
    ("ie", "ي"),
    ("aa", "ا"),
    ("ai", "اي"),
    ("ay", "اي"),
]

# Single character map for Franco/Arabizi -> Arabic script
SINGLE_CHAR_MAP: Dict[str, str] = {
    "2": "ء",
    "3": "ع",
    "4": "ش",
    "5": "خ",
    "6": "ط",
    "7": "ح",
    "8": "غ",
    "9": "ق",
    "a": "ا",
    "b": "ب",
    "c": "ك",
    "d": "د",
    "e": "ي",
    "f": "ف",
    "g": "ج",
    "h": "ه",
    "i": "ي",
    "j": "ج",
    "k": "ك",
    "l": "ل",
    "m": "م",
    "n": "ن",
    "o": "و",
    "p": "ب",
    "q": "ق",
    "r": "ر",
    "s": "س",
    "t": "ت",
    "u": "و",
    "v": "ف",
    "w": "و",
    "x": "كس",
    "y": "ي",
    "z": "ز",
}


def collapse_elongation(word: str) -> Tuple[str, bool]:
    """Collapse 3+ consecutive repeated chars to 1 (for lexicon lookup) and return flag."""
    had_elong = bool(ELONGATION_REPEAT_RE.search(word))
    collapsed = ELONGATION_REPEAT_RE.sub(r"\1", word)
    return collapsed, had_elong


def _phonetic_skeleton(franco_word: str) -> str:
    """Strip short vowels and collapse repeats to align Franco spelling variants."""
    w = franco_word.lower()
    w = ELONGATION_REPEAT_RE.sub(r"\1", w)
    # Keep initial vowel if present, strip internal a/e/i/o/u
    if len(w) <= 2:
        return w
    return w[0] + re.sub(r"[aeiou]", "", w[1:])


def rule_based_transliterate(token: str) -> str:
    """Context-aware rule-based Franco/Arabizi -> Arabic script transliteration."""
    w = token.lower().strip()
    if not w:
        return token

    # Handle elongated letters: collapse 3+ repeats to 1 before rule mapping
    w, _ = collapse_elongation(w)

    out: List[str] = []
    i = 0
    # Handle leading 'el' / 'al' definite article when followed by 2+ chars
    if (w.startswith("el") or w.startswith("al")) and len(w) >= 4:
        out.append("ال")
        i = 2

    while i < len(w):
        matched = False
        for src, tgt in DIGRAPH_RULES:
            if w.startswith(src, i):
                out.append(tgt)
                i += len(src)
                matched = True
                break
        if matched:
            continue

        ch = w[i]
        # Context rule for '2' at word start -> 'ا' (e.g., 2ol -> اول / قول) vs medial 'ء'
        if ch == "2" and i == 0:
            out.append("ا")
        # Context rule: '1' is not an Arabizi consonant; keep only if not inside Franco
        elif ch in SINGLE_CHAR_MAP:
            # Skip short internal 'e'/'a' vowels inside consonant clusters if preceded & followed
            # by consonants to reduce over-insertion of ا/ي (e.g. "gedan" -> "جدن" -> close to جدا).
            if ch in {"e", "a"} and 0 < i < len(w) - 1 and w[i - 1] not in "aeiou" and w[i + 1] not in "aeiou":
                if ch == "a" and i == len(w) - 2:
                    out.append("ا")
                # omit short medial 'e' between consonants
            else:
                out.append(SINGLE_CHAR_MAP[ch])
        else:
            out.append(ch)
        i += 1

    # Context rule: trailing 'a' often represents ta-marbuta or alif in Egyptian Franco
    res = "".join(out)
    return res if res else token


@dataclass
class TokenNormInfo:
    """Per-token normalization output and provenance metadata."""

    original: str
    normalized: str
    is_franco: bool
    is_elongated: bool
    source: str  # 'unchanged' | 'dialect_map' | 'lexicon' | 'ranker' | 'rule'


@dataclass
class ArabiziNormalizer:
    """Hybrid lexicon + nearest-candidate ranker + rule-based Franco/dialect normalizer."""

    lexicon: Dict[str, str] = field(default_factory=lambda: dict(CORE_FRANCO_LEXICON))
    use_ranker: bool = True
    ranker_threshold: float = 0.80
    english_guard: set = field(default_factory=lambda: set(COMMON_ENGLISH_GUARD))

    def __post_init__(self) -> None:
        self._keys_by_len: Dict[int, List[str]] = {}
        self._skeleton_map: Dict[str, List[str]] = {}
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        self._keys_by_len.clear()
        self._skeleton_map.clear()
        for k in self.lexicon:
            self._keys_by_len.setdefault(len(k), []).append(k)
            skel = _phonetic_skeleton(k)
            self._skeleton_map.setdefault(skel, []).append(k)

    @classmethod
    def from_lexicon_file(
        cls,
        lexicon_path: Optional[Path] = None,
        use_ranker: bool = True,
        ranker_threshold: float = 0.80,
    ) -> "ArabiziNormalizer":
        """Load training-derived Arabizi lexicon JSON and merge with verified core."""
        merged = dict(CORE_FRANCO_LEXICON)
        if lexicon_path is not None and lexicon_path.exists():
            extra = json.loads(lexicon_path.read_text(encoding="utf-8"))
            for k, v in extra.items():
                k_low = str(k).lower().strip()
                if k_low and k_low not in merged:
                    merged[k_low] = str(v).strip()
        return cls(
            lexicon=merged,
            use_ranker=use_ranker,
            ranker_threshold=ranker_threshold,
        )

    def is_franco_candidate(self, token: str) -> bool:
        """Decide whether a token is a Franco/Arabizi candidate rather than English/Arabic/number."""
        if not token or token in {"<URL>", "<USER>", "<NUM>"}:
            return False
        if ARABIC_CHAR_RE.search(token):
            return False
        if PURE_NUMBER_RE.match(token):
            return False
        if not LATIN_LETTER_RE.search(token):
            return False

        low = token.lower()
        collapsed, _ = collapse_elongation(low)

        # Digits 2-9 mixed with Latin letters (e.g., 3ayez, 7aga, so2al) are almost always Franco
        if FRANCO_DIGIT_RE.search(low) and LATIN_LETTER_RE.search(low):
            # Guard common English abbreviations like "24h", "3d", "4k", "mp3", "ps5"
            if re.match(r"^(\d+[a-z]{1}|[a-z]{1,2}\d+)$", low) and low not in self.lexicon:
                return False
            return True

        # Exact or collapsed hit in Franco lexicon (e.g., "gamda", "gedaaaan", "el")
        if low in self.lexicon or collapsed in self.lexicon:
            return True

        # Do not touch known English words
        if low in self.english_guard or collapsed in self.english_guard:
            return False

        # Phonetic skeleton match against core Franco words (for variants like "kwayees")
        if self.use_ranker and len(collapsed) >= 4:
            skel = _phonetic_skeleton(collapsed)
            if skel in self._skeleton_map:
                for cand in self._skeleton_map[skel]:
                    if cand not in self.english_guard and SequenceMatcher(None, collapsed, cand).ratio() >= self.ranker_threshold:
                        return True
        return False

    def _rank_lexicon_candidate(self, low: str) -> Optional[str]:
        """Find nearest verified lexicon entry using phonetic skeleton + edit similarity."""
        collapsed, _ = collapse_elongation(low)
        skel = _phonetic_skeleton(collapsed)

        candidates = list(self._skeleton_map.get(skel, []))
        if not candidates:
            for length in range(max(2, len(collapsed) - 2), len(collapsed) + 3):
                candidates.extend(self._keys_by_len.get(length, []))

        best_key: Optional[str] = None
        best_score = 0.0
        for cand in candidates:
            if cand[0] != collapsed[0]:
                continue
            score = SequenceMatcher(None, collapsed, cand).ratio()
            if score > best_score:
                best_score = score
                best_key = cand

        if best_key is not None and best_score >= self.ranker_threshold:
            return self.lexicon[best_key]
        return None

    def transliterate_known_franco(self, token: str) -> TokenNormInfo:
        """Transliterate a token known to be Franco/Arabizi (bypasses English guard)."""
        _, is_elong = collapse_elongation(token)
        low = token.lower().strip()
        collapsed, _ = collapse_elongation(low)

        if low in self.lexicon:
            return TokenNormInfo(token, self.lexicon[low], True, is_elong, "lexicon")
        if collapsed in self.lexicon:
            return TokenNormInfo(token, self.lexicon[collapsed], True, is_elong, "lexicon")

        if self.use_ranker:
            ranked = self._rank_lexicon_candidate(low)
            if ranked is not None:
                return TokenNormInfo(token, ranked, True, is_elong, "ranker")

        return TokenNormInfo(token, rule_based_transliterate(low), True, is_elong, "rule")

    def normalize_token(self, token: str) -> TokenNormInfo:
        """Normalize a single token (Franco, dialect Arabic variant, or passthrough)."""
        _, is_elong = collapse_elongation(token)

        # 1. Dialect Arabic-script canonicalization
        if ARABIC_CHAR_RE.search(token):
            collapsed_ar, _ = collapse_elongation(token)
            if token in DIALECT_VARIANT_MAP:
                return TokenNormInfo(token, DIALECT_VARIANT_MAP[token], False, is_elong, "dialect_map")
            if collapsed_ar in DIALECT_VARIANT_MAP:
                return TokenNormInfo(token, DIALECT_VARIANT_MAP[collapsed_ar], False, is_elong, "dialect_map")
            return TokenNormInfo(token, token, False, is_elong, "unchanged")

        # 2. Check if Franco candidate (safe for mixed English+Franco sentences)
        if not self.is_franco_candidate(token):
            return TokenNormInfo(token, token, False, is_elong, "unchanged")

        return self.transliterate_known_franco(token)

    def normalize_tokens(self, tokens: List[str]) -> Tuple[List[str], List[TokenNormInfo]]:
        """Normalize a list of tokens with strict 1-to-1 length preservation."""
        infos = [self.normalize_token(t) for t in tokens]
        norm_tokens = [info.normalized for info in infos]
        assert len(norm_tokens) == len(tokens), "Token alignment invariant violated!"
        return norm_tokens, infos
