"""Word-level and character-level vocabulary & encoding for Model 1 (from scratch)."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import torch

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
CLS_TOKEN = "<cls>"
PAD_ID = 0
UNK_ID = 1


class WordVocab:
    """Word vocabulary built strictly from the training split (no dev/test leakage)."""

    def __init__(self, stoi: Dict[str, int]) -> None:
        self.stoi = stoi
        self.itos = {idx: tok for tok, idx in stoi.items()}

    @classmethod
    def build(
        cls,
        token_sequences: Iterable[List[str]],
        min_freq: int = 2,
        max_size: Optional[int] = None,
    ) -> "WordVocab":
        counts: Counter[str] = Counter()
        for seq in token_sequences:
            counts.update(seq)

        stoi: Dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        sorted_items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        for tok, freq in sorted_items:
            if freq < min_freq:
                continue
            if tok in stoi:
                continue
            if max_size is not None and len(stoi) >= max_size:
                break
            stoi[tok] = len(stoi)
        return cls(stoi)

    def __len__(self) -> int:
        return len(self.stoi)

    def encode_sequence(self, tokens: List[str], max_len: int) -> Tuple[List[int], List[int]]:
        """Encode tokens to (input_ids, attention_mask) truncated/padded to max_len."""
        trimmed = tokens[:max_len]
        ids = [self.stoi.get(t, UNK_ID) for t in trimmed]
        mask = [1] * len(ids)
        pad_len = max_len - len(ids)
        if pad_len > 0:
            ids.extend([PAD_ID] * pad_len)
            mask.extend([0] * pad_len)
        return ids, mask

    def oov_rate(self, token_sequences: Iterable[List[str]]) -> Dict[str, float]:
        """Compute token-level and type-level OOV rate on a split."""
        total_toks = 0
        oov_toks = 0
        types_seen = set()
        types_oov = set()
        for seq in token_sequences:
            for tok in seq:
                total_toks += 1
                types_seen.add(tok)
                if tok not in self.stoi:
                    oov_toks += 1
                    types_oov.add(tok)
        return {
            "total_tokens": total_toks,
            "oov_tokens": oov_toks,
            "token_oov_rate": oov_toks / max(1, total_toks),
            "unique_types": len(types_seen),
            "oov_types": len(types_oov),
            "type_oov_rate": len(types_oov) / max(1, len(types_seen)),
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.stoi, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "WordVocab":
        stoi = json.loads(path.read_text(encoding="utf-8"))
        return cls(stoi)


class CharVocab:
    """Character-level vocabulary built from training tokens for Char-CNN feature branch."""

    def __init__(self, stoi: Dict[str, int]) -> None:
        self.stoi = stoi
        self.itos = {idx: ch for ch, idx in stoi.items()}

    @classmethod
    def build(cls, token_sequences: Iterable[List[str]], min_freq: int = 2) -> "CharVocab":
        counts: Counter[str] = Counter()
        for seq in token_sequences:
            for tok in seq:
                counts.update(list(tok))
        stoi: Dict[str, int] = {PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}
        for ch, freq in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if freq >= min_freq and ch not in stoi:
                stoi[ch] = len(stoi)
        return cls(stoi)

    def __len__(self) -> int:
        return len(self.stoi)

    def encode_sequence(self, tokens: List[str], max_len: int, max_char_len: int = 16) -> List[List[int]]:
        """Encode tokens -> [max_len, max_char_len] character IDs."""
        trimmed = tokens[:max_len]
        mat: List[List[int]] = []
        for tok in trimmed:
            c_ids = [self.stoi.get(c, UNK_ID) for c in tok[:max_char_len]]
            c_ids.extend([PAD_ID] * (max_char_len - len(c_ids)))
            mat.append(c_ids)
        while len(mat) < max_len:
            mat.append([PAD_ID] * max_char_len)
        return mat

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.stoi, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "CharVocab":
        return cls(json.loads(path.read_text(encoding="utf-8")))


def batch_encode_scratch(
    token_sequences: List[List[str]],
    word_vocab: WordVocab,
    max_len: int,
    char_vocab: Optional[CharVocab] = None,
    max_char_len: int = 16,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Vectorize a batch of token lists into PyTorch tensors for Model 1."""
    ids_list, mask_list, char_list = [], [], []
    for toks in token_sequences:
        ids, mask = word_vocab.encode_sequence(toks, max_len=max_len)
        ids_list.append(ids)
        mask_list.append(mask)
        if char_vocab is not None:
            char_list.append(char_vocab.encode_sequence(toks, max_len=max_len, max_char_len=max_char_len))

    input_ids = torch.tensor(ids_list, dtype=torch.long)
    attention_mask = torch.tensor(mask_list, dtype=torch.long)
    char_ids = torch.tensor(char_list, dtype=torch.long) if char_vocab is not None else None
    return input_ids, attention_mask, char_ids
