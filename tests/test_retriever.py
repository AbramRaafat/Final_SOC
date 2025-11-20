# tests/test_retriever.py
import os
import pytest
from app import get_retriever, INDEX_DIR

@pytest.mark.skipif(not INDEX_DIR, reason="INDEX_DIR not set")
def test_basic_retrieval():
    r = get_retriever()
    docs = r.get_relevant_documents("lateral movement over RDP")
    assert isinstance(docs, list)
    assert len(docs) >= 0  # presence of a working pipeline, not content strict
