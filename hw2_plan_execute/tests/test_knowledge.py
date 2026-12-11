"""Тести бази знань ChromaDB та інструмента search_knowledge (Agentic RAG)."""

import pytest
from pydantic import ValidationError

from knowledge import KNOWLEDGE_DOCS, get_knowledge_collection, search_knowledge


def test_knowledge_base_has_at_least_eight_documents():
    assert len(KNOWLEDGE_DOCS) >= 8
    assert len({doc["id"] for doc in KNOWLEDGE_DOCS}) == len(KNOWLEDGE_DOCS)


def test_each_document_is_a_meaningful_passage():
    for doc in KNOWLEDGE_DOCS:
        sentences = [s for s in doc["text"].split(".") if s.strip()]
        assert len(sentences) >= 2, doc["id"]


def test_collection_stores_all_documents(tmp_path):
    collection = get_knowledge_collection(tmp_path / "chroma_test")
    assert collection.count() == len(KNOWLEDGE_DOCS)


def test_search_returns_three_results_with_visa_document_first():
    text = search_knowledge.invoke({"query": "visa-free stay for Ukrainian citizens in the EU"})
    lines = text.splitlines()
    assert len(lines) == 3
    assert lines[0].startswith("[visa-schengen-90-days]")


def test_search_finds_insurance_document():
    text = search_knowledge.invoke({"query": "travel medical insurance requirement for Schengen visa"})
    assert text.splitlines()[0].startswith("[insurance-eu-medical]")


def test_search_rejects_too_short_query():
    with pytest.raises(ValidationError):
        search_knowledge.invoke({"query": "EU"})
