# tests/test_loader.py
import os
import pytest
from app import get_retriever, INDEX_DIR

def test_loader_missing_artifact(monkeypatch):
    monkeypatch.setenv("INDEX_DIR", "indexes/nonexistent_dir")
    with pytest.raises(Exception):
        get_retriever()

@pytest.mark.skipif(not INDEX_DIR, reason="INDEX_DIR not set")
def test_loader_success_if_present():
    # Will raise if invalid
    r = get_retriever()
    assert r is not None
