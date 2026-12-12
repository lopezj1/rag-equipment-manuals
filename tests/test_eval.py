"""The evaluation set format and a retrieval-only regression run on the fixture manuals."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.retrieval.base import Chunk
from eval.benchmark import parse_args, run
from eval.evalset import (
    EvalQuestion,
    EvalSet,
    answer_score,
    attachment_id_for,
    hit_rank,
    load_evalset,
)
from tests.indexing_helpers import HashEmbedder

EVAL = Path(__file__).parent.parent / "eval"


@pytest.mark.parametrize("name", ["questions.yaml", "fixture_questions.yaml"])
def test_eval_files_are_valid(name):
    evalset = load_evalset(EVAL / name)
    assert evalset.questions
    for q in evalset.questions:
        assert q.pages and all(p >= 1 for p in q.pages)


def test_unknown_item_is_rejected():
    with pytest.raises(ValueError, match="unknown item"):
        EvalSet.model_validate(
            {
                "items": {},
                "questions": [
                    {"question": "q", "item": "x", "expected_answer": "a", "expected_page": 1}
                ],
            }
        )


def test_scoring():
    evalset = load_evalset(EVAL / "fixture_questions.yaml")
    q = evalset.questions[0]  # tractor, page 2
    att = attachment_id_for("tractor-x100.pdf")
    chunks = [
        Chunk(text="", attachment_id=att, page=1),
        Chunk(text="", attachment_id=attachment_id_for("mower-m20.pdf"), page=2),
        Chunk(text="", attachment_id=att, page=2),
    ]
    assert hit_rank(chunks, q, evalset) == 3
    assert hit_rank(chunks[:2], q, evalset) is None
    q2 = EvalQuestion(
        question="q", item="tractor", expected_answer="3.2 quarts", expected_page=[2, 3]
    )
    assert hit_rank(chunks[:1] + [Chunk(text="", attachment_id=att, page=3)], q2, evalset) == 2
    assert answer_score("Capacity is 3.2  Quarts with filter.", q) == 1.0
    assert answer_score("About three quarts.", q) == 0.0


async def test_retrieval_regression_on_fixture(tmp_path):
    """Every fixture question finds its page within the item's manuals (offline)."""
    args = parse_args(["--fixture", "--parser", "pdf_text", "--workdir", str(tmp_path), "--k", "3"])
    report = await run(args, embedder=HashEmbedder())
    [summary] = report["summary"]
    assert summary["error"] is None
    assert summary["hit@3"] == 1.0
    assert summary["index_llm_calls"] == 0 and summary["answer_score"] is None
    for q in report["systems"][0]["questions"]:
        # item filter: only the question's item's manual comes back
        assert {att for att, _ in q["retrieved"]} == {
            attachment_id_for(f"{'tractor-x100' if q['item'] == 'tractor' else 'mower-m20'}.pdf")
        }
    assert list(tmp_path.glob("report-*.json"))


def test_llm_calls_need_explicit_permission(capsys):
    with pytest.raises(SystemExit):
        parse_args(["--fixture", "--answer"])
    assert "--allow-llm-calls" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parse_args(["--fixture", "--systems", "lightrag"])
    assert parse_args(["--fixture", "--answer", "--allow-llm-calls"]).answer
