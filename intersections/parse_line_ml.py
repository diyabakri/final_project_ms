"""Fast whitespace line tokenization."""

from __future__ import annotations

MAXINWORD: int = 100
MAXWORDS: int = 100

inputline: str = ""
words: list[str] = [""] * MAXWORDS
nwords: int = 0


def parse_space_line(line: str) -> list[str]:
    """Split line on whitespace into at most MAXWORDS tokens of length <= MAXINWORD."""
    global words, nwords

    tokens = line.split(None, MAXWORDS)
    if not tokens:
        nwords = 0
        return []

    if len(tokens) > MAXWORDS:
        tokens = tokens[:MAXWORDS]
    tokens = [t[:MAXINWORD] for t in tokens]

    nwords = len(tokens)
    words = tokens + [""] * (MAXWORDS - nwords)
    return tokens
