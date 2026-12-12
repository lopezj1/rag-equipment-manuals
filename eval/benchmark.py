"""Indexing benchmark for ADR 0002: plain chunks in sqlite-vec vs LightRAG.

For each system it measures, on the manuals and questions of an eval set:

- indexing time per manual (parse + chunk + embed, or LightRAG's graph extraction) and the
  number of LLM calls and characters indexing needed (the cost driver);
- retrieval: hit@1, hit@k and MRR, where a hit is a chunk from the question's item's manual
  on the expected page, with the same ``item_id`` filter the app uses;
- with ``--answer``: an answer from the configured LLM (``LLM_*`` settings) over the retrieved
  chunks, scored by the question's keywords; answers are kept in the report for review.

Nothing calls an LLM unless ``--allow-llm-calls`` is given (``--answer`` and the ``lightrag``
system both need it). Embeddings are always local (fastembed).

Usage::

    # offline smoke test on the generated fixture manuals (no API key, no LLM)
    uv run python -m eval.benchmark --fixture --parser pdf_text

    # the real comparison (3-5 manuals in data/eval-manuals, eval/questions.yaml filled in)
    uv run python -m eval.benchmark --manuals data/eval-manuals --questions eval/questions.yaml
    LLM_PROVIDER=openai_compat LLM_BASE_URL=... LLM_MODEL=... LLM_API_KEY=... \\
      uv run --with lightrag-hku python -m eval.benchmark --manuals data/eval-manuals \\
      --systems sqlite_vec,lightrag --answer --allow-llm-calls

LightRAG is not a project dependency any more; ``uv run --with lightrag-hku`` adds it for
the run only.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import statistics
import sys
import time
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel

from companion.chat.service import ChatService
from companion.config import Settings
from companion.ingest.embed import Embedder, FastEmbedder
from companion.ingest.indexer import ManualIndexer
from companion.ingest.parse import Element, Parser, build_parser
from companion.ingest.service import sha256_hex
from companion.llm.base import LLM, Message
from companion.retrieval.base import Chunk
from companion.retrieval.sqlite_vec import ChunkStore, SqliteVecRetriever
from eval.evalset import EvalSet, answer_score, attachment_id_for, hit_rank, load_evalset

EVAL_DIR = Path(__file__).parent


# --- LLM call accounting ---------------------------------------------------------------------


@dataclass
class LLMUsage:
    calls: int = 0
    input_chars: int = 0
    output_chars: int = 0


class CountingLLM:
    """Wraps an ``LLM`` and counts calls and characters (token counts vary by provider)."""

    def __init__(self, inner: LLM) -> None:
        self.inner = inner
        self.usage = LLMUsage()

    def _count_in(self, messages: list[Message], system: str | None) -> None:
        self.usage.calls += 1
        self.usage.input_chars += len(system or "") + sum(len(m.content) for m in messages)

    async def complete(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> str:
        self._count_in(messages, system)
        text = await self.inner.complete(messages, system=system, max_tokens=max_tokens)
        self.usage.output_chars += len(text)
        return text

    async def stream(
        self, messages: list[Message], *, system: str | None = None, max_tokens: int = 2048
    ) -> AsyncIterator[str]:
        self._count_in(messages, system)
        async for delta in self.inner.stream(messages, system=system, max_tokens=max_tokens):
            self.usage.output_chars += len(delta)
            yield delta

    async def structured(self, messages, schema, *, system=None, max_tokens=4096):
        self._count_in(messages, system)
        result = await self.inner.structured(messages, schema, system=system, max_tokens=max_tokens)
        self.usage.output_chars += len(result.model_dump_json())
        return result


# --- systems under test ----------------------------------------------------------------------


class System(Protocol):
    name: str

    async def index(
        self, attachment_id: str, item_id: str, pdf: Path, metadata: dict[str, str]
    ) -> None: ...

    async def search(self, query: str, *, item_id: str | None = None, k: int = 5) -> list[Chunk]:
        """Also makes the system usable as a ``Retriever`` for ``ChatService``."""
        ...

    async def close(self) -> None: ...


class SqliteVecSystem:
    """The production pipeline (``ManualIndexer`` + ``SqliteVecRetriever``) in a scratch dir."""

    name = "sqlite_vec"

    def __init__(self, workdir: Path, parser: Parser, embedder: Embedder, max_chars: int):
        self.store = ChunkStore(workdir / "index.db", model=embedder.model_name, dim=embedder.dim)
        self.indexer = ManualIndexer(
            self.store, parser, embedder, workdir / "manuals", max_chunk_chars=max_chars
        )
        self.retriever = SqliteVecRetriever(self.store, embedder)

    async def index(self, attachment_id, item_id, pdf, metadata) -> None:
        await self.indexer.index(attachment_id, item_id, pdf, metadata)

    async def search(self, query, *, item_id=None, k=5) -> list[Chunk]:
        return await self.retriever.search(query, item_id=item_id, k=k)

    async def close(self) -> None:
        self.store.close()


def _page_markdown(elements: list[Element]) -> dict[int, str]:
    pages: dict[int, list[str]] = {}
    for el in elements:
        text = f"{'#' * (el.level + 1)} {el.text}" if el.kind == "heading" else el.text
        pages.setdefault(el.page, []).append(text)
    return {page: "\n\n".join(parts) for page, parts in pages.items()}


class LightRAGSystem:
    """LightRAG (the engine under RAG-Anything) over the same parsed pages and embeddings.

    Each page is inserted as its own document (``file_path = <attachment>#page=<n>``) so
    retrieved chunks keep a page. LightRAG cannot filter by item, so ``item_id`` is applied
    after retrieval, as the removed legacy adapter did.
    """

    name = "lightrag"

    def __init__(self, workdir: Path, parser: Parser, embedder: Embedder, llm: LLM, mode: str):
        try:
            import lightrag  # noqa: F401
        except ImportError as exc:  # pragma: no cover - depends on the --with flag
            raise SystemExit(
                "lightrag is not installed: run with `uv run --with lightrag-hku python -m "
                "eval.benchmark ...`"
            ) from exc
        self.workdir = workdir
        self.parser = parser
        self.embedder = embedder
        self.llm = llm
        self.mode = mode
        self.items: dict[str, str] = {}  # attachment_id -> item_id
        self._rag: Any = None

    async def _get(self) -> Any:
        if self._rag is None:
            import numpy as np
            from lightrag import LightRAG
            from lightrag.utils import EmbeddingFunc

            llm, embedder = self.llm, self.embedder

            async def llm_func(prompt, system_prompt=None, history_messages=None, **kwargs):
                messages = [Message(**m) for m in history_messages or []]
                messages.append(Message(role="user", content=prompt))
                return await llm.complete(messages, system=system_prompt, max_tokens=4096)

            async def embed(texts: list[str]):
                vectors = await asyncio.to_thread(embedder.embed_documents, list(texts))
                return np.array(vectors, dtype=np.float32)

            self._rag = LightRAG(
                working_dir=str(self.workdir / "lightrag"),
                llm_model_func=llm_func,
                embedding_func=EmbeddingFunc(
                    embedding_dim=embedder.dim, max_token_size=512, func=embed
                ),
            )
            await self._rag.initialize_storages()
            try:
                from lightrag.kg.shared_storage import initialize_pipeline_status

                await initialize_pipeline_status()
            except ImportError:  # pragma: no cover - older/newer LightRAG
                pass
        return self._rag

    async def index(self, attachment_id, item_id, pdf, metadata) -> None:
        rag = await self._get()
        elements = await asyncio.to_thread(self.parser.parse, pdf)
        pages = _page_markdown(elements)
        self.items[attachment_id] = item_id
        await rag.ainsert(
            list(pages.values()),
            ids=[f"{attachment_id}-p{p}" for p in pages],
            file_paths=[f"{attachment_id}#page={p}" for p in pages],
        )

    async def search(self, query, *, item_id=None, k=5) -> list[Chunk]:
        from lightrag import QueryParam

        rag = await self._get()
        result = await rag.aquery_data(query, param=QueryParam(mode=self.mode, chunk_top_k=k * 3))
        chunks: list[Chunk] = []
        for rank, raw in enumerate(result.get("data", {}).get("chunks", [])):
            source = str(raw.get("file_path", ""))
            attachment_id, _, page = source.partition("#page=")
            chunk_item = self.items.get(attachment_id)
            if item_id is not None and chunk_item != item_id:
                continue
            chunks.append(
                Chunk(
                    text=raw.get("content", ""),
                    item_id=chunk_item,
                    attachment_id=attachment_id,
                    page=int(page) if page.isdigit() else None,
                    score=1.0 / (rank + 1),
                )
            )
        return chunks[:k]

    async def close(self) -> None:
        if self._rag is not None:
            await self._rag.finalize_storages()


# --- the run ---------------------------------------------------------------------------------


@dataclass
class QuestionResult:
    question: str
    item: str
    expected_page: int | list[int]
    retrieved: list[tuple[str, int | None]]
    rank: int | None
    retrieval_seconds: float
    answer: str | None = None
    answer_score: float | None = None
    answer_seconds: float | None = None


@dataclass
class SystemReport:
    system: str
    index_seconds: dict[str, float] = field(default_factory=dict)
    chunks: int | None = None
    indexing_llm: LLMUsage = field(default_factory=LLMUsage)
    answer_llm: LLMUsage = field(default_factory=LLMUsage)
    questions: list[QuestionResult] = field(default_factory=list)
    error: str | None = None

    def summary(self, k: int) -> dict[str, Any]:
        ranks = [q.rank for q in self.questions]
        n = len(ranks) or 1
        scores = [q.answer_score for q in self.questions if q.answer_score is not None]
        return {
            "system": self.system,
            "index_s_total": round(sum(self.index_seconds.values()), 1),
            "index_llm_calls": self.indexing_llm.calls,
            "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
            f"hit@{k}": round(sum(r is not None for r in ranks) / n, 3),
            "mrr": round(sum(1 / r for r in ranks if r) / n, 3),
            "answer_score": round(statistics.mean(scores), 3) if scores else None,
            "error": self.error,
        }


def _manual_paths(evalset: EvalSet, manuals_dir: Path) -> dict[str, Path]:
    paths = {name: manuals_dir / name for name in evalset.manual_files()}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        raise SystemExit("missing manuals: " + ", ".join(missing))
    return paths


async def run_system(
    system: System,
    evalset: EvalSet,
    manuals: dict[str, Path],
    *,
    k: int,
    answer_llm: CountingLLM | None,
    indexing_llm: CountingLLM | None,
) -> SystemReport:
    report = SystemReport(system.name)
    try:
        for item in evalset.items.values():
            for name in item.manuals:
                pdf = manuals[name]
                metadata = {
                    "content_hash": sha256_hex(pdf.read_bytes()),
                    "filename": name,
                    **item.metadata(),
                }
                start = time.perf_counter()
                await system.index(attachment_id_for(name), item.item_id, pdf, metadata)
                report.index_seconds[name] = round(time.perf_counter() - start, 2)
                print(f"  [{system.name}] indexed {name} in {report.index_seconds[name]} s")
        if indexing_llm is not None:
            report.indexing_llm = LLMUsage(**asdict(indexing_llm.usage))
        if isinstance(system, SqliteVecSystem):
            report.chunks = system.store.chunk_count()

        chat = ChatService(system, answer_llm, k=k) if answer_llm is not None else None
        before = LLMUsage(**asdict(answer_llm.usage)) if answer_llm else None
        for q in evalset.questions:
            item_id = evalset.items[q.item].item_id
            start = time.perf_counter()
            chunks = await system.search(q.question, item_id=item_id, k=k)
            result = QuestionResult(
                question=q.question,
                item=q.item,
                expected_page=q.expected_page,
                retrieved=[(c.attachment_id, c.page) for c in chunks],
                rank=hit_rank(chunks, q, evalset),
                retrieval_seconds=round(time.perf_counter() - start, 3),
            )
            if chat is not None:
                start = time.perf_counter()
                answer = await chat.answer(q.question, item_id=item_id)
                result.answer = answer.text
                result.answer_score = answer_score(answer.text, q)
                result.answer_seconds = round(time.perf_counter() - start, 2)
            report.questions.append(result)
        if answer_llm is not None and before is not None:
            u = answer_llm.usage
            report.answer_llm = LLMUsage(
                u.calls - before.calls,
                u.input_chars - before.input_chars,
                u.output_chars - before.output_chars,
            )
    except Exception as exc:  # report and continue with the next system
        report.error = f"{type(exc).__name__}: {exc}"
        print(f"  [{system.name}] failed: {report.error}", file=sys.stderr)
    finally:
        await system.close()
    return report


def _print_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    cols = list(rows[0])
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))


class _Args(BaseModel):
    manuals: Path | None
    questions: Path
    fixture: bool
    systems: list[str]
    parser: str | None
    k: int
    answer: bool
    allow_llm_calls: bool
    lightrag_mode: str
    workdir: Path
    keep: bool


def parse_args(argv: list[str] | None = None) -> _Args:
    p = argparse.ArgumentParser(prog="python -m eval.benchmark", description=__doc__.split("\n")[0])
    p.add_argument("--manuals", type=Path, help="directory with the eval set's PDFs")
    p.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.yaml")
    p.add_argument(
        "--fixture", action="store_true", help="use the generated fixture manuals and questions"
    )
    p.add_argument("--systems", default="sqlite_vec", help="comma list: sqlite_vec,lightrag")
    p.add_argument("--parser", choices=["docling", "pdf_text"], help="default: EMBEDDING_PARSER")
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--answer", action="store_true", help="also generate and score answers")
    p.add_argument(
        "--allow-llm-calls",
        action="store_true",
        help="permit LLM calls (answers, LightRAG indexing/queries); may cost money",
    )
    p.add_argument("--lightrag-mode", default="mix", help="LightRAG query mode")
    p.add_argument("--workdir", type=Path, default=Path("data/benchmark"))
    p.add_argument("--keep", action="store_true", help="keep the scratch indexes")
    ns = p.parse_args(argv)
    args = _Args(**{**vars(ns), "systems": [s.strip() for s in ns.systems.split(",") if s.strip()]})
    unknown = set(args.systems) - {"sqlite_vec", "lightrag"}
    if unknown:
        p.error(f"unknown systems: {', '.join(sorted(unknown))}")
    if (args.answer or "lightrag" in args.systems) and not args.allow_llm_calls:
        p.error("--answer and the lightrag system call the LLM; add --allow-llm-calls")
    if not args.fixture and args.manuals is None:
        p.error("give --manuals DIR (or --fixture)")
    return args


async def run(args: _Args, *, embedder: Embedder | None = None) -> dict[str, Any]:
    settings = Settings()
    run_dir = args.workdir / datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir.mkdir(parents=True, exist_ok=True)
    if args.fixture:
        from eval.fixture import write_fixture_manuals

        manuals_dir = run_dir / "fixture-manuals"
        write_fixture_manuals(manuals_dir)
        questions = EVAL_DIR / "fixture_questions.yaml"
    else:
        manuals_dir, questions = args.manuals, args.questions
    evalset = load_evalset(questions)
    manuals = _manual_paths(evalset, manuals_dir)

    emb_settings = settings.embedding
    if args.parser:
        emb_settings = emb_settings.model_copy(update={"parser": args.parser})
    parser = build_parser(emb_settings)
    embedder = embedder or FastEmbedder(
        emb_settings, cache_dir=settings.data_dir / "cache" / "fastembed"
    )

    llm: LLM | None = None
    if args.allow_llm_calls:
        from companion.llm.factory import build_llm

        llm = build_llm(settings.llm)

    reports: list[SystemReport] = []
    for name in args.systems:
        print(f"== {name}")
        workdir = run_dir / name
        indexing_llm = None
        if name == "sqlite_vec":
            system: System = SqliteVecSystem(
                workdir, parser, embedder, emb_settings.max_chunk_chars
            )
        else:
            assert llm is not None
            indexing_llm = CountingLLM(llm)
            system = LightRAGSystem(workdir, parser, embedder, indexing_llm, args.lightrag_mode)
        answer_llm = CountingLLM(llm) if (args.answer and llm is not None) else None
        reports.append(
            await run_system(
                system,
                evalset,
                manuals,
                k=args.k,
                answer_llm=answer_llm,
                indexing_llm=indexing_llm,
            )
        )

    summary = [r.summary(args.k) for r in reports]
    report = {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "questions_file": str(questions),
        "parser": emb_settings.parser,
        "embedding_model": embedder.model_name,
        "llm": f"{settings.llm.provider}:{settings.llm.model}" if llm else None,
        "k": args.k,
        "summary": summary,
        "systems": [asdict(r) for r in reports],
    }
    report_path = args.workdir / f"report-{run_dir.name}.json"
    report_path.write_text(json.dumps(report, indent=2, default=str))
    print()
    _print_table(summary)
    print(f"\nreport: {report_path}")
    if not args.keep:
        shutil.rmtree(run_dir, ignore_errors=True)
    return report


def main(argv: list[str] | None = None) -> None:
    asyncio.run(run(parse_args(argv)))


if __name__ == "__main__":
    main()
