# Annotation Guidelines: Arabic–Franco–English Code-Switching & Sentiment (`docs/ANNOTATION_GUIDELINES.md`)

## 1. Overview & Task Scope
Each social-media sentence is annotated on **two layers**:
1. **Token-Level Language Identification (LID)** (`AR`, `EN`, `OTHER_NE`), plus script metadata (`arabic`, `franco`, `english`, `other`).
2. **Sentence-Level Sentiment** (`Negative`, `Neutral`, `Positive`).

---

## 2. Privacy & Anonymization Rules
- Replace all `@username` handles with `<USER>` (never store real usernames or profile links).
- Replace all URLs with `<URL>`.
- Remove phone numbers, email addresses, or private personal identifiers before annotation.

---

## 3. Token-Level Language Identification Rules

| Unified Tag | Scope & Definition | Examples |
|---|---|---|
| **`AR`** | Any **Modern Standard Arabic (MSA)** word, **Egyptian/Dialectal Arabic** word in Arabic script, OR **Franco/Arabizi** transliteration of Arabic (including Arabizi numerals `2,3,5,6,7,8,9` and Arabic clitics like `el-`, `w-`). | `كانت`, `النهارده`, `3ayez`, `7aga`, `gamda`, `gedan`, `msh`, `el`, `wallahi` |
| **`EN`** | Standard **English** lexical words, common English slang/abbreviations, and English words inflected with minimal Latin affixes. | `movie`, `weekend`, `literally`, `amazing`, `exam`, `bug`, `deadline` |
| **`OTHER_NE`** | **Named Entities** (people, brands, places, teams, platforms, titles regardless of script), **punctuation**, **emojis**, **pure numbers**, **hashtags/placeholders** (`<USER>`, `<URL>`), and unintelligible tokens. | `Cairo`, `Netflix`, `مصر`, `Zamalek`, `2025`, `!!`, `😍`, `<USER>` |

### Boundary & Tie-Breaking Rules
1. **Loanwords vs. English switches:** Words spelled in Latin script following English orthography (`movie`, `coffee`, `laptop`, `deadline`) are tagged **`EN`** even when preceded by Arabic/Franco determiner `el` (e.g., `el` $\rightarrow$ `AR`, `movie` $\rightarrow$ `EN`).
2. **Named Entities vs. Language:** Proper nouns (`Netflix`, `iPhone`, `القاهرة`, `Salah`) are always tagged **`OTHER_NE`**, even if the word has an English or Arabic dictionary meaning.
3. **Franco with digits:** Any Latin+numeral Arabizi word (`3ayez`, `7elwa`, `ta3ban`, `5alas`, `so2al`) is tagged **`AR`** (with script metadata `franco`).
4. **Pure numbers & punctuation:** Digits like `10/10`, `2025`, `?`, `!!`, `😂` are **`OTHER_NE`**.

---

## 4. Sentence-Level Sentiment Rules

| Label | Definition | Examples |
|---|---|---|
| **`Positive`** | Expresses praise, excitement, satisfaction, gratitude, or clear positive evaluation (including positive emojis). | `"el movie كانت gamda gedan 😍"` |
| **`Negative`** | Expresses frustration, disappointment, anger, complaint, sadness, or negative evaluation (including negated praise like `"msh kwayes"`). | `"el internet zft fash5 today 😡"` |
| **`Neutral`** | Factual statements, questions without emotional stance, schedules, or balanced mixed statements without dominant polarity. | `"handesa exam tomorrow at 9 am in Cairo"` |

### Negation & Sarcasm Rule
- Always evaluate polarity **after** resolving dialectal negation (`mesh` / `msh` / `مش` / `مفيش`): e.g., `"el service msh kwayesa"` $\rightarrow$ **`Negative`**, NOT `Positive`.
- Emojis (`😡`, `💔`, `😍`, `🔥`) disambiguate short or sarcastic utterances.

---

## 5. Quality Assurance & Inter-Annotator Agreement (IAA)
- An overlapping subset of **100 sentences** is annotated independently by **two annotators** (Annotator A and Annotator B) without viewing each other's labels.
- Agreement is measured using **Cohen's $\kappa$** and **Krippendorff's $\alpha$** separately for token-level LID and sentence-level sentiment. Disagreements are adjudicated by consensus to form the final gold release.
