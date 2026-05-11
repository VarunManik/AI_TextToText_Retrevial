"""Text cleaning utilities applied uniformly across the corpus.

Operations:

* NFKC Unicode normalisation
* whitespace collapse
* citation-marker stripping (e.g. ``[12]``, ``(Smith et al., 2024)``)
* LaTeX-command stripping (e.g. ``\\textbf{...}``, ``\\cite{...}``)
"""
from __future__ import annotations

import re
import unicodedata


_RE_CITATION_BRACKET = re.compile(r"\[\d{1,3}(?:[\u2013,\s\d]+)?\]")
_RE_CITATION_PAREN = re.compile(
    r"\(([A-Z][A-Za-z\-]+(?:\s+et\s+al\.?)?,?\s+\d{4}[a-z]?)\)"
)
_RE_LATEX_CMD = re.compile(r"\\(?:textbf|textit|emph|cite[a-z]*|ref|label|url)\{[^}]*\}")
_RE_WS = re.compile(r"\s+")


def normalise(text: str) -> str:
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _RE_LATEX_CMD.sub("", text)
    text = _RE_CITATION_BRACKET.sub("", text)
    text = _RE_CITATION_PAREN.sub("", text)
    text = _RE_WS.sub(" ", text).strip()
    return text
