"""Turn raw help articles into chunks and build the search index.

Run: python ingest.py
"""
import json
import re
from pathlib import Path

import config

HEADING = re.compile(r"^#{1,3}\s+(.+?)\s*$", re.MULTILINE)


def split_sections(text: str, default_title: str) -> list[tuple[str, str]]:
    """Split markdown on #/##/### headings into (heading, body) pairs.

    Plain text without headings becomes a single section.
    """
    matches = list(HEADING.finditer(text))
    if not matches:
        return [(default_title, text.strip())] if text.strip() else []

    sections = []
    preamble = text[: matches[0].start()].strip()
    if preamble:
        sections.append((default_title, preamble))
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[m.end() : end].strip()
        if body:
            sections.append((m.group(1), body))
    return sections


# Coarsest to finest: paragraph, line, sentence, word.
SEPARATORS = ["\n\n", "\n", ". ", " "]


def split_recursive(text: str, size: int, separators: list[str]) -> list[str]:
    """Break text into pieces of at most `size` characters.

    Tries the coarsest separator first. Only pieces that are still too long are split again
    with the next, finer separator. The separator stays attached to the piece so no text is lost.
    """
    if len(text) <= size:
        return [text]
    if not separators:  # no separator left: hard cut
        return [text[i : i + size] for i in range(0, len(text), size)]

    sep, finer = separators[0], separators[1:]
    parts = text.split(sep)
    if len(parts) == 1:  # this separator doesn't occur, try the next one
        return split_recursive(text, size, finer)

    pieces: list[str] = []
    for i, part in enumerate(parts):
        if i < len(parts) - 1:
            part += sep
        pieces.extend(split_recursive(part, size, finer) if len(part) > size else [part])
    return pieces


def merge_pieces(pieces: list[str], size: int, overlap: int) -> list[str]:
    """Pack small pieces into chunks of up to `size` characters.

    When a chunk is full, the last pieces (up to `overlap` characters) are carried
    into the next chunk so context isn't lost at the boundary.
    """
    chunks: list[str] = []
    current: list[str] = []
    length = 0
    for piece in pieces:
        if current and length + len(piece) > size:
            chunks.append("".join(current).strip())
            while current and (length > overlap or length + len(piece) > size):
                length -= len(current.pop(0))
        current.append(piece)
        length += len(piece)
    if current:
        chunks.append("".join(current).strip())
    return [c for c in chunks if c]


def chunk_text(
    text: str, size: int = config.CHUNK_CHARS, overlap: int = config.CHUNK_OVERLAP
) -> list[str]:
    """Recursive character splitting with overlap."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    if not text.strip():
        return []
    return merge_pieces(split_recursive(text, size, SEPARATORS), size, overlap)


def make_chunks(rel_path: str, text: str) -> list[dict]:
    """Chunk one document. Each chunk is prefixed with 'title > heading' so it
    stays understandable (and searchable) on its own."""
    title = Path(rel_path).stem.replace("_", " ").replace("-", " ")
    out = []
    for heading, body in split_sections(text, title):
        for piece in chunk_text(body):
            out.append(
                {
                    "source": rel_path,
                    "heading": heading,
                    "text": f"{title} > {heading}\n{piece}",
                }
            )
    return out


def build_index() -> None:
    # Heavy imports live here so the pure functions above stay cheap to test.
    import faiss
    import numpy as np
    from sentence_transformers import SentenceTransformer

    chunks: list[dict] = []
    for path in sorted(config.DOCS_DIR.rglob("*")):
        if path.suffix.lower() not in {".md", ".txt"}:
            continue
        rel = path.relative_to(config.DOCS_DIR).as_posix()
        for chunk in make_chunks(rel, path.read_text(encoding="utf-8")):
            chunk["id"] = len(chunks)
            chunks.append(chunk)
    if not chunks:
        raise SystemExit(f"No .md or .txt files found in {config.DOCS_DIR}")

    embedder = SentenceTransformer(config.EMBED_MODEL)
    vecs = embedder.encode(
        [c["text"] for c in chunks], normalize_embeddings=True, show_progress_bar=True
    )
    index = faiss.IndexFlatIP(vecs.shape[1])  # inner product on unit vectors == cosine
    index.add(np.asarray(vecs, dtype="float32"))

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(config.INDEX_DIR / "faiss.index"))
    (config.INDEX_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False))
    # Remember which embedding model built the index so a mismatch is caught at load time.
    (config.INDEX_DIR / "meta.json").write_text(
        json.dumps({"embed_model": config.EMBED_MODEL, "n_chunks": len(chunks)})
    )
    print(f"Indexed {len(chunks)} chunks from {config.DOCS_DIR}")


if __name__ == "__main__":
    build_index()
