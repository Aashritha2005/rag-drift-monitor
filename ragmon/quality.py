"""Reading evaluation runs and deciding, per question, whether the system got
it right.

The run format is the one produced by the RAG eval harness used on the Campus
Policy Finder: a JSON object with `system`, `description` and `records`, where
each record is one question with what the system retrieved, cited and answered.

The pass rule is the harness's end-to-end rule, restated here so this tool can
score a run without importing it:

    answered the right page with the right fact, or refused a question the
    handbooks do not cover.

`normalize` is deliberately forgiving (letters, digits, '.' and ',' only) so a
curly quote or a line break in a PDF cannot turn a correct answer into a wrong
one.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

_KEEP = set("abcdefghijklmnopqrstuvwxyz0123456789., ")


def normalize(text: str) -> str:
    out = [ch if ch in _KEEP else " " for ch in text.lower()]
    return re.sub(r"\s+", " ", "".join(out)).strip()


@dataclass
class Record:
    item_id: str
    split: str
    answerable: bool
    question: str
    doc: str | None
    gold_page: int | None
    answer: str
    abstained: bool
    retrieved: list[tuple[str, int]] = field(default_factory=list)
    citations: list[tuple[str, int]] = field(default_factory=list)
    answer_key: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def has_keys(self) -> bool:
        if not self.answer_key:
            return False
        text = normalize(self.answer)
        return all(normalize(k) in text for k in self.answer_key)

    def cites_gold(self) -> bool:
        return self.doc is not None and (self.doc, self.gold_page) in self.citations

    def page_hit_at(self, k: int) -> bool:
        return self.doc is not None and (self.doc, self.gold_page) in self.retrieved[:k]

    def passed(self) -> bool:
        """End to end: right answer with the right page, or a correct refusal."""
        if not self.answerable:
            return self.abstained
        return (not self.abstained) and self.has_keys() and self.cites_gold()


@dataclass
class Run:
    path: str
    system: str
    description: str
    records: list[Record]

    def by_id(self, split: str | None = None) -> dict[str, Record]:
        return {
            r.item_id: r
            for r in self.records
            if split is None or r.split == split
        }


def _as_pairs(value) -> list[tuple[str, int]]:
    out = []
    for item in value or []:
        if isinstance(item, (list, tuple)) and len(item) == 2:
            out.append((str(item[0]), int(item[1])))
    return out


def load_run(path: str | Path) -> Run:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    records = []
    for r in data.get("records", []):
        records.append(
            Record(
                item_id=str(r.get("item_id")),
                split=str(r.get("split", "")),
                answerable=bool(r.get("answerable")),
                question=str(r.get("question", "")),
                doc=r.get("doc"),
                gold_page=r.get("gold_page"),
                answer=str(r.get("answer", "")),
                abstained=bool(r.get("abstained")),
                retrieved=_as_pairs(r.get("retrieved")),
                citations=_as_pairs(r.get("citations")),
                answer_key=list(r.get("answer_key") or []),
                meta=dict(r.get("meta") or {}),
            )
        )
    if not records:
        raise ValueError(f"{path}: no records in run file")
    return Run(
        path=str(path),
        system=str(data.get("system", "unknown")),
        description=str(data.get("description", "")),
        records=records,
    )
