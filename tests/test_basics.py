"""Fast unit tests for the pure logic. No models, index, or API key required.

Run: pytest
"""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingest import chunk_text, make_chunks, split_sections  # noqa: E402
from pipeline import check_citations  # noqa: E402
from retriever import rrf, tokenize  # noqa: E402


# ---- chunking
def test_chunk_text_splits_on_paragraphs_first():
    text = "First paragraph here.\n\nSecond paragraph here.\n\nThird paragraph here."
    chunks = chunk_text(text, size=45, overlap=10)
    assert chunks[0] == "First paragraph here."  # cut at a paragraph boundary
    assert chunks[1].startswith("Second paragraph")
    assert all(len(c) <= 45 for c in chunks)


def test_chunk_text_carries_overlap_between_chunks():
    chunks = chunk_text("aaaa. bbbb. cccc. dddd.", size=12, overlap=6)
    assert chunks == ["aaaa. bbbb.", "bbbb. cccc.", "cccc. dddd."]


def test_chunk_text_hard_cuts_when_no_separator_exists():
    chunks = chunk_text("x" * 100, size=30, overlap=5)
    assert all(len(c) <= 30 for c in chunks)
    assert sum(len(c) for c in chunks) == 100


def test_chunk_text_short_and_empty():
    assert chunk_text("short text", size=50, overlap=10) == ["short text"]
    assert chunk_text("", size=50, overlap=10) == []


def test_chunk_text_rejects_bad_overlap():
    with pytest.raises(ValueError):
        chunk_text("a b c", size=3, overlap=3)


def test_split_sections_uses_headings():
    text = "Intro line\n\n# Reset\nGo to settings.\n\n## Billing\nSee invoices."
    sections = split_sections(text, "faq")
    assert [h for h, _ in sections] == ["faq", "Reset", "Billing"]
    assert sections[1][1] == "Go to settings."


def test_split_sections_plain_text():
    assert split_sections("just text", "doc") == [("doc", "just text")]
    assert split_sections("   ", "doc") == []


def test_make_chunks_prefixes_breadcrumb():
    chunks = make_chunks("account/password-reset.md", "# Steps\nClick the link.")
    assert chunks[0]["source"] == "account/password-reset.md"
    assert chunks[0]["text"].startswith("password reset > Steps")


# ---- retrieval
def test_rrf_prefers_documents_found_by_both_retrievers():
    dense = [1, 2, 3]
    sparse = [3, 4, 1]
    fused = rrf([dense, sparse])
    assert fused[0] in {1, 3}  # appears in both lists
    assert set(fused) == {1, 2, 3, 4}


def test_tokenize_lowercases_and_splits():
    assert tokenize("Error-404: Not Found!") == ["error", "404", "not", "found"]


# ---- citation check
def test_check_citations_valid():
    assert check_citations("Do X [1]. Then Y [2][1].", n_sources=3) == {1, 2}


def test_check_citations_missing_or_out_of_range():
    assert check_citations("No citations here.", n_sources=3) is None
    assert check_citations("Made up source [5].", n_sources=3) is None
    assert check_citations("Zero is invalid [0].", n_sources=3) is None
