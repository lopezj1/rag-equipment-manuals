"""The evaluation set format (``eval/questions.yaml``) and its scoring."""

from __future__ import annotations

import re
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, model_validator

from companion.retrieval.base import Chunk


class EvalItem(BaseModel):
    item_id: str
    asset_id: str | None = None
    manufacturer: str | None = None
    model: str | None = None
    manuals: list[str]

    def metadata(self) -> dict[str, str]:
        fields = {"asset_id": self.asset_id, "manufacturer": self.manufacturer, "model": self.model}
        return {k: v for k, v in fields.items() if v}


class EvalQuestion(BaseModel):
    question: str
    item: str
    expected_answer: str
    expected_page: int | list[int]
    manual: str | None = None
    keywords: list[str] = Field(default_factory=list)

    @property
    def pages(self) -> set[int]:
        p = self.expected_page
        return set(p) if isinstance(p, list) else {p}

    @property
    def answer_keywords(self) -> list[str]:
        return self.keywords or [self.expected_answer]


class EvalSet(BaseModel):
    items: dict[str, EvalItem]
    questions: list[EvalQuestion]

    @model_validator(mode="after")
    def _references(self) -> EvalSet:
        for q in self.questions:
            if q.item not in self.items:
                raise ValueError(f"question {q.question!r}: unknown item {q.item!r}")
            if q.manual and q.manual not in self.items[q.item].manuals:
                raise ValueError(f"question {q.question!r}: {q.manual} is not a manual of {q.item}")
        return self

    def manual_files(self) -> list[str]:
        return [m for item in self.items.values() for m in item.manuals]


def load_evalset(path: Path) -> EvalSet:
    return EvalSet.model_validate(yaml.safe_load(path.read_text()))


def attachment_id_for(filename: str) -> str:
    """Stable benchmark attachment id for a manual file name."""
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(filename).stem).strip("-.") or "manual"
    return f"eval-{slug}"[:120]


def hit_rank(chunks: list[Chunk], question: EvalQuestion, evalset: EvalSet) -> int | None:
    """1-based rank of the first chunk from the right manual and an expected page."""
    files = [question.manual] if question.manual else evalset.items[question.item].manuals
    wanted = {attachment_id_for(f) for f in files}
    for rank, chunk in enumerate(chunks, 1):
        if chunk.attachment_id in wanted and chunk.page in question.pages:
            return rank
    return None


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def answer_score(answer: str, question: EvalQuestion) -> float:
    """Share of the question's keywords found in ``answer`` (1.0 = all)."""
    keywords = question.answer_keywords
    found = sum(_norm(k) in _norm(answer) for k in keywords)
    return found / len(keywords)
