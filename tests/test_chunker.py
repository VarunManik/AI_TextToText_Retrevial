from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from cognitive_rag.preprocessing.chunker import chunk_document


def test_chunker_respects_size():
    text = "Sentence one. " * 200
    chunks = chunk_document("doc_x", text, {}, chunk_size=50, overlap=8)
    assert len(chunks) >= 5
    for c in chunks:
        assert len(c.text.split()) <= 50 + 8


def test_chunker_metadata_propagated():
    chunks = chunk_document("doc_y", "hello world", {"k": 1},
                            chunk_size=10, overlap=2)
    assert chunks[0].parent_doc_id == "doc_y"
    assert chunks[0].parent_metadata == {"k": 1}


def test_chunker_short_text_single_chunk():
    chunks = chunk_document("doc_z", "short", {}, chunk_size=100, overlap=10)
    assert len(chunks) == 1
    assert chunks[0].text == "short"
