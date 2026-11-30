"""Serve exact excerpts for questions covered by an explicitly scoped FAQ."""
import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

import config


@lru_cache(maxsize=8)
def load_rules(path: Path) -> tuple:
    if not path.is_file():
        return ()
    entries = json.loads(path.read_text(encoding="utf-8"))
    return tuple(
        (entry["source"], entry["heading"], re.compile(pattern))
        for entry in entries
        for pattern in entry["patterns"]
    )


class SimilarQuestions:
    """Compare a query with supported and unsupported training questions."""

    def __init__(self, embedder, path: Path):
        self.embedder = embedder
        self.vectors = None
        if not path.is_file():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["embed_model"] != config.EMBED_MODEL or not data["examples"]:
            return
        self.source = data["source"]
        self.headings = [example["heading"] for example in data["examples"]]
        self.vectors = embedder.encode(
            [example["question"] for example in data["examples"]], normalize_embeddings=True
        )

    def target(self, question: str) -> tuple[str, str] | None:
        if self.vectors is None:
            return None
        vector = self.embedder.encode([question], normalize_embeddings=True)[0]
        scores = self.vectors @ vector
        best = int(np.argmax(scores))
        heading = self.headings[best]
        if heading is None or scores[best] < 0.90:
            return None
        competing = max(
            (score for score, label in zip(scores, self.headings) if label != heading),
            default=scores[best],
        )
        if scores[best] - competing >= 0.04:
            return self.source, heading
        return None


def match(
    question: str, chunks: list[dict], similar: SimilarQuestions | None = None
) -> tuple[str, dict] | None:
    normalized = " ".join(question.casefold().replace("’", "'").split()).rstrip("?.!")
    targets = {
        (source, heading)
        for source, heading, pattern in load_rules(config.DOCS_DIR / "faq.json")
        if pattern.fullmatch(normalized)
    }
    if not targets and similar is not None:
        target = similar.target(question)
        if target is not None:
            targets.add(target)
    if len(targets) != 1:
        return None
    sections = [chunk for chunk in chunks if (chunk["source"], chunk["heading"]) in targets]
    if len(sections) != 1:
        return None
    section = sections[0]
    _, _, excerpt = section["text"].partition("\n")
    if excerpt.strip():
        return excerpt.strip(), section
    return None
