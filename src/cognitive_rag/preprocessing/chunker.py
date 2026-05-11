"""Token-aware recursive text chunker.

We avoid heavyweight BPE tokenizers (which would require downloading a
model from HuggingFace) by using a deterministic whitespace tokenizer.
Per the EDA in the Phase 3 report, whitespace tokens are ~1.3x BPE
tokens on average for English academic prose; the chunk-size defaults in
``PipelineSettings`` are stated in whitespace tokens to keep the
relationship transparent.

The splitter recurses on a list of separators (paragraph, sentence,
clause, word) until each piece is below the target chunk size.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from .cleaner import normalise


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    parent_doc_id: str
    text: str
    start_token: int
    end_token: int
    parent_metadata: dict


def _tokens(text: str) -> list[str]:
    return text.split()


def _greedy_pack(units: list[str], chunk_size: int,
                 overlap: int) -> list[str]:
    """Pack a list of text 'units' into chunks of at most ``chunk_size``
    whitespace tokens, with ``overlap`` carry-over."""
    chunks: list[str] = []
    buf: list[str] = []
    buf_tokens = 0
    for unit in units:
        unit_tokens = len(_tokens(unit))
        if unit_tokens > chunk_size:
            # The unit alone exceeds the target; split it on words.
            words = _tokens(unit)
            for start in range(0, len(words), chunk_size - overlap):
                piece = " ".join(words[start:start + chunk_size])
                chunks.append(piece)
            buf, buf_tokens = [], 0
            continue
        if buf_tokens + unit_tokens > chunk_size and buf:
            chunks.append(" ".join(buf).strip())
            # Carry the last `overlap` tokens forward.
            carry = _tokens(chunks[-1])[-overlap:] if overlap > 0 else []
            buf = ([" ".join(carry)] if carry else []) + [unit]
            buf_tokens = len(carry) + unit_tokens
        else:
            buf.append(unit)
            buf_tokens += unit_tokens
    if buf:
        chunks.append(" ".join(buf).strip())
    return [c for c in chunks if c]


def _split_recursive(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(_tokens(text)) <= chunk_size:
        return [text]
    for sep in ("\n\n", "\n", ". ", "; ", ", ", " "):
        if sep in text:
            units = [u + (sep if sep != " " else "") for u in text.split(sep) if u]
            packed = _greedy_pack(units, chunk_size, overlap)
            if all(len(_tokens(p)) <= chunk_size + overlap for p in packed):
                return packed
    # Fallback: hard word-level split.
    return _greedy_pack(_tokens(text), chunk_size, overlap)


def chunk_document(doc_id: str, text: str, metadata: dict,
                   chunk_size: int = 256, overlap: int = 40) -> list[Chunk]:
    """Split a document into ``Chunk`` records."""
    cleaned = normalise(text)
    pieces = _split_recursive(cleaned, chunk_size=chunk_size, overlap=overlap)
    out: list[Chunk] = []
    cursor = 0
    for i, piece in enumerate(pieces):
        n = len(_tokens(piece))
        out.append(Chunk(
            chunk_id=f"{doc_id}::c{i:03d}",
            parent_doc_id=doc_id,
            text=piece,
            start_token=cursor,
            end_token=cursor + n,
            parent_metadata=dict(metadata),
        ))
        cursor += n
    return out


def chunk_corpus(docs: Iterable, chunk_size: int = 256,
                 overlap: int = 40) -> list[Chunk]:
    """Chunk every document in a corpus. ``docs`` is iterable of objects
    that expose ``doc_id``, ``abstract`` and ``to_dict``."""
    out: list[Chunk] = []
    for doc in docs:
        meta = doc.to_dict() if hasattr(doc, "to_dict") else dict(doc)
        # Combine title and abstract into the chunking text, since title
        # often carries decisive lexical signal for retrieval.
        text = f"{meta.get('title', '')}. {meta.get('abstract', '')}".strip()
        out.extend(chunk_document(doc.doc_id, text, meta,
                                  chunk_size=chunk_size, overlap=overlap))
    return out
