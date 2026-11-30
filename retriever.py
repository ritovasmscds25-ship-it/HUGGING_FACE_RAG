"""Hybrid retrieval: dense vectors + BM25, fused with RRF, reranked by a cross-encoder."""
import json
import re

import numpy as np

import config
from faq import SimilarQuestions


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal rank fusion: merge ranked lists without having to tune score weights.

    A document's fused score is the sum of 1 / (k + rank) over every list it appears in.
    """
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused, key=fused.get, reverse=True)


class Retriever:
    def __init__(self) -> None:
        # Heavy imports are deferred so unit tests can import this module cheaply.
        import faiss
        from rank_bm25 import BM25Okapi
        from sentence_transformers import CrossEncoder, SentenceTransformer

        meta_path = config.INDEX_DIR / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError("Index not found. Run: python ingest.py")
        meta = json.loads(meta_path.read_text())
        if meta["embed_model"] != config.EMBED_MODEL:
            raise RuntimeError(
                f"Index was built with {meta['embed_model']} but EMBED_MODEL is "
                f"{config.EMBED_MODEL}. Re-run: python ingest.py"
            )

        self.chunks: list[dict] = json.loads((config.INDEX_DIR / "chunks.json").read_text())
        self.index = faiss.read_index(str(config.INDEX_DIR / "faiss.index"))
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.embedder = SentenceTransformer(config.EMBED_MODEL)
        self.reranker = CrossEncoder(config.RERANK_MODEL)
        self.faq_examples = SimilarQuestions(self.embedder, config.DOCS_DIR / "faq-examples.json")

    def dense(self, query: str, k: int) -> list[int]:
        q = self.embedder.encode([config.QUERY_PREFIX + query], normalize_embeddings=True)
        _, ids = self.index.search(np.asarray(q, dtype="float32"), k)
        return [int(i) for i in ids[0] if i != -1]  # -1 means "fewer than k results"

    def sparse(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(scores)[::-1][:k]]

    def search(
        self,
        query: str,
        top_n: int = config.TOP_N,
        candidates: int = config.CANDIDATES,
        mode: str = "rerank",
    ) -> list[dict]:
        """mode: 'dense' | 'bm25' | 'hybrid' | 'rerank'. Production uses 'rerank';
        the other modes exist so eval.py can show what each stage adds."""
        if mode == "dense":
            ids = self.dense(query, candidates)
        elif mode == "bm25":
            ids = self.sparse(query, candidates)
        else:
            ids = rrf([self.dense(query, candidates), self.sparse(query, candidates)])
            ids = ids[:candidates]

        hits = [dict(self.chunks[i]) for i in ids]
        if mode == "rerank" and hits:
            scores = self.reranker.predict([(query, h["text"]) for h in hits])
            for h, s in zip(hits, scores):
                h["score"] = float(s)
            hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:top_n]
