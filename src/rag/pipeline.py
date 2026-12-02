"""Documentation-grounded RAG pipeline using multilingual embeddings + FAISS."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import faiss
import numpy as np
from src.utils.hf_env import configure_hf_cache

configure_hf_cache(offline=False)
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT_DIR / "docs" / "app_docs"
DEFAULT_EMBED_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@dataclass
class DocChunk:
    chunk_id: int
    source_file: str
    section: str
    text: str


def chunk_markdown_files(docs_dir: Path = DOCS_DIR, max_chars: int = 550) -> List[DocChunk]:
    """Split markdown docs by headings and paragraphs into clean retrieval chunks."""
    chunks: List[DocChunk] = []
    cid = 0
    for md_file in sorted(docs_dir.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        current_section = md_file.stem
        buffer: List[str] = []

        def flush() -> None:
            nonlocal cid, buffer
            joined = "\n".join(buffer).strip()
            if joined:
                chunks.append(
                    DocChunk(
                        chunk_id=cid,
                        source_file=md_file.name,
                        section=current_section,
                        text=joined,
                    )
                )
                cid += 1
            buffer = []

        for line in content.splitlines():
            if line.startswith("#"):
                flush()
                current_section = line.lstrip("#").strip()
                buffer.append(line)
            elif not line.strip() and sum(len(x) for x in buffer) >= max_chars:
                flush()
            else:
                buffer.append(line)
        flush()
    return chunks


class DocumentationRAG:
    """FAISS-backed retrieval-augmented QA strictly grounded in docs/app_docs/."""

    def __init__(
        self,
        docs_dir: Path = DOCS_DIR,
        embed_model_name: str = DEFAULT_EMBED_MODEL,
        min_score_threshold: float = 0.26,
    ) -> None:
        self.docs_dir = docs_dir
        self.embed_model_name = embed_model_name
        self.min_score_threshold = min_score_threshold
        self.chunks = chunk_markdown_files(docs_dir)
        self.embedder = SentenceTransformer(embed_model_name)

        texts = [f"{c.section}\n{c.text}" for c in self.chunks]
        embs = self.embedder.encode(texts, normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        self.dim = embs.shape[1]
        self.index = faiss.IndexFlatIP(self.dim)
        self.index.add(embs)

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[DocChunk, float]]:
        """Retrieve top-k chunks with cosine similarity scores."""
        if not query.strip():
            return []
        q_emb = self.embedder.encode([query], normalize_embeddings=True, convert_to_numpy=True).astype("float32")
        scores, indices = self.index.search(q_emb, min(top_k, len(self.chunks)))
        results: List[Tuple[DocChunk, float]] = []
        for idx, sc in zip(indices[0], scores[0]):
            if idx >= 0:
                results.append((self.chunks[int(idx)], float(sc)))
        return results

    def answer(self, query: str, top_k: int = 3) -> Dict[str, object]:
        """Return strictly grounded answer with inline source citations or abstention."""
        retrieved = self.retrieve(query, top_k=top_k)
        if not retrieved or retrieved[0][1] < self.min_score_threshold:
            return {
                "query": query,
                "grounded": False,
                "abstained": True,
                "top_score": retrieved[0][1] if retrieved else 0.0,
                "answer": (
                    "This question is not covered in the application documentation "
                    f"(top retrieval similarity={retrieved[0][1]:.3f} < threshold={self.min_score_threshold:.2f})."
                    if retrieved
                    else "No documentation chunks matched your query."
                ),
                "retrieved": [
                    {
                        "source_file": c.source_file,
                        "section": c.section,
                        "score": s,
                        "text": c.text,
                    }
                    for c, s in retrieved
                ],
            }

        # Extractive grounded synthesis: rank sentences inside top-k chunks by lexical + embedding overlap
        q_words = set(re.findall(r"[A-Za-z0-9\u0600-\u06FF]+", query.lower()))
        candidate_sents: List[Tuple[float, str, str]] = []
        for chunk, chunk_score in retrieved:
            if chunk_score < self.min_score_threshold * 0.85:
                continue
            for raw_line in chunk.text.splitlines():
                clean_line = raw_line.strip(" -#*")
                if len(clean_line) < 15:
                    continue
                l_words = set(re.findall(r"[A-Za-z0-9\u0600-\u06FF]+", clean_line.lower()))
                overlap = len(q_words & l_words) / max(1, len(q_words))
                rank_score = 0.65 * chunk_score + 0.35 * overlap
                candidate_sents.append((rank_score, clean_line, f"{chunk.source_file} § {chunk.section}"))

        candidate_sents.sort(key=lambda x: -x[0])
        selected = candidate_sents[:3]
        if not selected:
            top_c, _ = retrieved[0]
            answer_text = f"{top_c.text} [Source: {top_c.source_file} § {top_c.section}]"
        else:
            lines = [f"- {sent} [`{cite}`]" for _, sent, cite in selected]
            answer_text = "\n".join(lines)

        return {
            "query": query,
            "grounded": True,
            "abstained": False,
            "top_score": retrieved[0][1],
            "answer": answer_text,
            "retrieved": [
                {
                    "source_file": c.source_file,
                    "section": c.section,
                    "score": s,
                    "text": c.text,
                }
                for c, s in retrieved
            ],
        }
