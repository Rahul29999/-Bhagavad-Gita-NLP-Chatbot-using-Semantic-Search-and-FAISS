from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

REQUIRED_COLUMNS = {
    "chapter", "verse", "shloka", "transliteration", "hinmeaning", "engmeaning"
}


@dataclass(frozen=True)
class VerseResult:
    chapter: int
    verse: int
    shloka: str
    transliteration: str
    english: str
    hindi: str
    score: float | None = None

    @property
    def reference(self) -> str:
        return f"Bhagavad Gita {self.chapter}.{self.verse}"


class GitaRetriever:
    """Validated CSV-backed verse retriever with exact lookup and FAISS search."""

    def __init__(self, csv_path: str | Path, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.csv_path = Path(csv_path)
        if not self.csv_path.is_file():
            raise FileNotFoundError(
                f"Dataset not found: {self.csv_path}. Place Bhagwad_Gita.csv in data/ "
                "or set GITA_DATA_PATH to its location."
            )

        frame = pd.read_csv(self.csv_path)
        frame.columns = [str(column).strip().lower() for column in frame.columns]
        missing = REQUIRED_COLUMNS.difference(frame.columns)
        if missing:
            raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

        for column in ("chapter", "verse"):
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame = frame.dropna(subset=["chapter", "verse", "engmeaning"]).copy()
        frame["chapter"] = frame["chapter"].astype(int)
        frame["verse"] = frame["verse"].astype(int)
        for column in ("shloka", "transliteration", "hinmeaning", "engmeaning"):
            frame[column] = frame[column].fillna("").astype(str).str.strip()
        frame = frame[frame["engmeaning"].str.len() > 0].reset_index(drop=True)
        if frame.empty:
            raise ValueError("Dataset contains no usable verses with English meanings.")

        self.frame = frame
        self.model = SentenceTransformer(model_name)
        self.texts = [
            f"Chapter {row.chapter} Verse {row.verse}: {row.engmeaning}"
            for row in frame.itertuples(index=False)
        ]
        vectors = self.model.encode(
            self.texts,
            convert_to_numpy=True,
            show_progress_bar=False,
            normalize_embeddings=True,
        )
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(frame):
            raise RuntimeError("Embedding generation returned an unexpected shape.")
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    @staticmethod
    def parse_reference(query: str) -> tuple[int, int] | None:
        patterns = (
            r"\bchapter\s+(\d+)\s+(?:shloka|shlok|verse)\s+(\d+)\b",
            r"\b(\d+)\s*\.\s*(\d+)\b",
        )
        for pattern in patterns:
            match = re.search(pattern, query, flags=re.IGNORECASE)
            if match:
                return int(match.group(1)), int(match.group(2))
        return None

    def _result(self, row: Any, score: float | None = None) -> VerseResult:
        return VerseResult(
            chapter=int(row.chapter),
            verse=int(row.verse),
            shloka=str(row.shloka),
            transliteration=str(row.transliteration),
            english=str(row.engmeaning),
            hindi=str(row.hinmeaning),
            score=score,
        )

    def exact_lookup(self, chapter: int, verse: int) -> VerseResult | None:
        matched = self.frame[
            (self.frame["chapter"] == chapter) & (self.frame["verse"] == verse)
        ]
        if matched.empty:
            return None
        return self._result(next(matched.itertuples(index=False)))

    def search(self, query: str, top_k: int = 5) -> list[VerseResult]:
        query = query.strip()
        if not query:
            return []
        if not 1 <= top_k <= 20:
            raise ValueError("top_k must be between 1 and 20.")

        reference = self.parse_reference(query)
        if reference:
            result = self.exact_lookup(*reference)
            return [result] if result else []

        vector = self.model.encode(
            [query], convert_to_numpy=True, show_progress_bar=False,
            normalize_embeddings=True,
        )
        vector = np.asarray(vector, dtype=np.float32)
        scores, indices = self.index.search(vector, min(top_k, len(self.frame)))
        results: list[VerseResult] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append(self._result(next(self.frame.iloc[[int(idx)]].itertuples(index=False)), float(score)))
        return results


def resolve_dataset_path() -> Path:
    configured = os.getenv("GITA_DATA_PATH")
    candidates = [Path(configured)] if configured else []
    candidates.extend([Path("data/Bhagwad_Gita.csv"), Path("Bhagwad_Gita.csv")])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]
