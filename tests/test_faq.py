import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import config
import pipeline
from faq import SimilarQuestions
from ingest import make_chunks


def test_faq_quotes_indexed_section_and_leaves_other_requests_to_retrieval(monkeypatch):
    document = Path("data/docs/example-password-reset.md")
    chunks = make_chunks(document.name, document.read_text(encoding="utf-8"))
    retriever = SimpleNamespace(chunks=chunks, search=lambda query: [])
    monkeypatch.setattr(pipeline, "classify_intent", lambda question: ("question", 1.0))

    result = pipeline.answer(retriever, "How do I reset my password?")
    section = next(chunk for chunk in chunks if chunk["heading"] == "Request a password reset link")
    assert result["action"] == "answered"
    assert result["answer"] == section["text"].split("\n", 1)[1] + " [1]"
    assert result["sources"] == [{"n": 1, "source": section["source"], "heading": section["heading"]}]

    mixed = pipeline.answer(retriever, "How do I reset my password and cancel my subscription?")
    assert mixed["action"] == "escalate"
    assert mixed["reason"] == "low_retrieval"


def test_similar_questions_require_a_clear_lead_over_unsupported_examples(tmp_path):
    examples = tmp_path / "examples.json"
    examples.write_text(json.dumps({
        "embed_model": config.EMBED_MODEL,
        "source": "article.md",
        "examples": [
            {"question": "covered", "heading": "Section"},
            {"question": "unsupported", "heading": None},
        ],
    }), encoding="utf-8")
    vectors = {
        "covered": [1.0, 0.0],
        "unsupported": [0.8, 0.6],
        "clear": [1.0, 0.0],
        "ambiguous": [0.955, 0.296],
    }
    embedder = SimpleNamespace(encode=lambda texts, **kwargs: np.array([vectors[t] for t in texts]))
    similar = SimilarQuestions(embedder, examples)

    assert similar.target("clear") == ("article.md", "Section")
    assert similar.target("ambiguous") is None
    assert similar.target("unsupported") is None
