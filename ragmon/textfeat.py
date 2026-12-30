"""Text features for traffic drift, with no model download.

Queries are short, so a hashed bag of words is enough to answer the question
that matters: are the questions arriving now about the same things as before?
A hashed vector is also cheap enough to permute a few hundred times, which is
how the similarity check gets a p-value without an embedding model.
"""
from __future__ import annotations

import math
import re
from collections import Counter

DIM = 256

STOP = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being do does did
can could should would may might must will shall i me my we our you your it its this that these those there their
what which who whom whose when where why how about into than then so such not no any all some each per also have
has had get got tell please give list explain describe many much long often""".split()
)

_WORD = re.compile(r"[a-z]+|\d+(?:[.,]\d+)*")


def words(text: str) -> list[str]:
    """Content words: lowercased, stopwords and single characters dropped.

    No stemming here on purpose: stemming hides the difference between
    "fees" and "fee" that a topic shift can show up in.
    """
    return [w for w in _WORD.findall(text.lower()) if w not in STOP and len(w) > 1]


def hashed_vector(text: str, idf: dict[str, float] | None = None) -> list[float]:
    """TF-IDF-weighted hashed bag of words, L2 normalised."""
    toks = words(text)
    vec = [0.0] * DIM
    if not toks:
        return vec
    counts = Counter(toks)
    for tok, c in counts.items():
        weight = (1 + math.log(c)) * (idf.get(tok, 1.0) if idf else 1.0)
        h = hash_token(tok)
        vec[h] += weight
    norm = math.sqrt(sum(v * v for v in vec))
    if norm > 0:
        vec = [v / norm for v in vec]
    return vec


def hash_token(tok: str) -> int:
    """Stable hash: Python's built-in hash() is salted per process, which would
    make two runs of the same report disagree."""
    h = 2166136261
    for ch in tok.encode("utf-8"):
        h ^= ch
        h = (h * 16777619) & 0xFFFFFFFF
    return h % DIM


def build_idf(docs: list[str]) -> dict[str, float]:
    """Smoothed inverse document frequency over the baseline window."""
    n = len(docs)
    df: Counter = Counter()
    for d in docs:
        df.update(set(words(d)))
    return {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}


def centroid(vectors: list[list[float]]) -> list[float]:
    if not vectors:
        return [0.0] * DIM
    acc = [0.0] * DIM
    for v in vectors:
        for i, x in enumerate(v):
            acc[i] += x
    norm = math.sqrt(sum(a * a for a in acc))
    return [a / norm for a in acc] if norm > 0 else acc


def cosine(a: list[float], b: list[float]) -> float:
    num = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return num / (na * nb)


def novelty_rate(current: list[str], baseline: list[str]) -> float:
    """Share of current content tokens the baseline never contained.

    A student body that starts asking about a new hostel block, a new exam
    rule or a new fee shows up here first: the vocabulary moves before the
    answers do.
    """
    base_vocab = set()
    for d in baseline:
        base_vocab.update(words(d))
    cur = [w for d in current for w in words(d)]
    if not cur:
        return 0.0
    return sum(1 for w in cur if w not in base_vocab) / len(cur)


def length_stats(docs: list[str]) -> list[int]:
    return [len(words(d)) for d in docs]
