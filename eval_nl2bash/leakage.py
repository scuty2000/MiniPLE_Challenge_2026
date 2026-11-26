"""Train/test leakage detection for NL2SH-ALFA (phase 2).

Two kinds of match are checked, for every train pair, against every test pair:

* exact: normalized train `nl` equals a normalized test `nl`, or the normalized
  train `bash` equals a normalized test `bash` or `bash2`;
* near-duplicate: Jaccard similarity of character n-gram sets
  (n = NGRAM, on the normalized strings) >= the declared threshold, computed
  separately for nl-vs-nl and command-vs-command (train `bash` vs test
  `bash` and `bash2`).

Normalization is deliberately simple and declared here:
  nl:      NFKC, lowercase, whitespace runs -> one space, strip, drop trailing . ? ! ; :
  command: NFKC, whitespace runs -> one space, strip, drop one trailing ';'
           (case is kept: Bash is case-sensitive)

The test split is never modified; only train ids are flagged.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Sequence

NGRAM = 3
# Declared on 2026-11-26, before any model output existed, after inspecting
# every test/train pair in the 0.7-0.8 bands (see splits/README.md): that band
# already contains true paraphrases, and flagging it costs only ~0.3% of train.
NL_THRESHOLD = 0.7
CMD_THRESHOLD = 0.7

_WS = re.compile(r"\s+")


def norm_nl(text: str) -> str:
    text = _WS.sub(" ", unicodedata.normalize("NFKC", text).lower()).strip()
    return re.sub(r"[\s.?!;:]+$", "", text)


def norm_cmd(text: str) -> str:
    text = _WS.sub(" ", unicodedata.normalize("NFKC", text)).strip()
    return text[:-1].rstrip() if text.endswith(";") and not text.endswith("\\;") else text


def ngrams(text: str, n: int = NGRAM) -> frozenset[str]:
    if len(text) <= n:
        return frozenset([text])
    return frozenset(text[i:i + n] for i in range(len(text) - n + 1))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    return inter / (len(a) + len(b) - inter)


def max_similarity(query: frozenset[str], pool: Sequence[frozenset[str]]
                   ) -> tuple[float, int]:
    """Best Jaccard of `query` against `pool`, with the pool position."""
    best, where = -1.0, -1
    la = len(query)
    for j, other in enumerate(pool):
        lb = len(other)
        # Upper bound min/max on Jaccard: skip pairs that cannot beat `best`.
        if min(la, lb) / max(la, lb, 1) <= best:
            continue
        s = jaccard(query, other)
        if s > best:
            best, where = s, j
    return best, where


def similar_pairs(queries: Sequence[frozenset[str]], pool: Sequence[frozenset[str]],
                  threshold: float) -> Iterable[tuple[int, int, float]]:
    """All (query i, pool j, sim) with sim >= threshold, using a length bound."""
    for i, a in enumerate(queries):
        la = len(a)
        for j, b in enumerate(pool):
            lb = len(b)
            if min(la, lb) < threshold * max(la, lb):
                continue
            s = jaccard(a, b)
            if s >= threshold:
                yield i, j, s


def find_test_leakage(train: list[dict], test: list[dict], *,
                      nl_threshold: float = NL_THRESHOLD,
                      cmd_threshold: float = CMD_THRESHOLD) -> dict[int, list[dict]]:
    """Map train id -> list of matches {reason, test_index, field, similarity}."""
    hits: dict[int, list[dict]] = {}

    def add(train_id, **match):
        hits.setdefault(train_id, []).append(match)

    test_nl = {}
    test_cmd = {}
    for t in test:
        test_nl.setdefault(norm_nl(t["nl"]), []).append(t["index"])
        for field in ("bash", "bash2"):
            if t.get(field):  # held-out sets without bash2 (NL2Bash, dev) are fine
                test_cmd.setdefault(norm_cmd(t[field]), []).append((t["index"], field))
    for r in train:
        for ti in test_nl.get(norm_nl(r["nl"]), []):
            add(r["id"], reason="exact_nl", test_index=ti, field="nl", similarity=1.0)
        for ti, field in test_cmd.get(norm_cmd(r["bash"]), []):
            add(r["id"], reason="exact_cmd", test_index=ti, field=field, similarity=1.0)

    train_nl = [ngrams(norm_nl(r["nl"])) for r in train]
    train_cmd = [ngrams(norm_cmd(r["bash"])) for r in train]
    q_nl = [ngrams(norm_nl(t["nl"])) for t in test]
    # near_* lists only matches that are not already exact after normalization.
    for i, j, s in similar_pairs(q_nl, train_nl, nl_threshold):
        if norm_nl(test[i]["nl"]) != norm_nl(train[j]["nl"]):
            add(train[j]["id"], reason="near_nl", test_index=test[i]["index"], field="nl",
                similarity=round(s, 4))
    for field in ("bash", "bash2"):
        rows = [t for t in test if t.get(field)]
        q_cmd = [ngrams(norm_cmd(t[field])) for t in rows]
        for i, j, s in similar_pairs(q_cmd, train_cmd, cmd_threshold):
            if norm_cmd(rows[i][field]) != norm_cmd(train[j]["bash"]):
                add(train[j]["id"], reason="near_cmd", test_index=rows[i]["index"], field=field,
                    similarity=round(s, 4))
    return hits
