import argparse
import json
import re
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.api.service import KnowledgeBaseService  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.formatting import extract_citation_indices, is_unsupported  # noqa: E402
from app.core.loaders import READERS  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((p / 100) * (len(ordered) - 1))))
    return ordered[index]


def load_questions(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text)


def parse_answer_citations(text: str, chunks: list) -> list[str]:
    sources: list[str] = []
    for number in extract_citation_indices(text):
        index = number - 1
        if 0 <= index < len(chunks):
            source = chunks[index].source
            if source not in sources:
                sources.append(source)
    return sources


def source_match(expected: list[str], found: list[str], mode: str) -> bool:
    if not expected:
        return False
    if mode == "all":
        return all(source in found for source in expected)
    return any(source in found for source in expected)


def build_settings(args):
    base = get_settings()
    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir
    changes = {
        "data_dir": data_dir,
        "upload_dir": data_dir / "uploads",
        "chroma_dir": data_dir / "chroma",
        "chunk_size": args.chunk_size,
        "chunk_overlap": args.overlap,
        "top_k": args.top_k,
        "min_score": args.min_score,
        "temperature": args.temperature,
    }
    if args.embed_model:
        changes["embed_model"] = args.embed_model
    return replace(base, **changes), data_dir


def evaluate(service: KnowledgeBaseService, settings, questions: list[dict]) -> dict:
    warmup_start = time.perf_counter()
    service.ask("公司上班时间是几点？")
    cold_start = time.perf_counter() - warmup_start

    records = []
    latencies = []
    for item in questions:
        raw = service.retrieve(item["question"], top_k=settings.top_k, min_score=0.0)
        raw_sources = [hit.source for hit in raw]
        usable = service.retrieve(
            item["question"], top_k=settings.top_k, min_score=settings.min_score
        )
        usable_sources = [hit.source for hit in usable]
        expected = item.get("expected_sources", [])
        mode = item.get("match", "any")

        start = time.perf_counter()
        answer, used = service.ask(item["question"])
        elapsed = time.perf_counter() - start
        text = answer if isinstance(answer, str) else "".join(answer)
        citation_sources = [hit.source for hit in used]
        answer_citation_sources = parse_answer_citations(text, used)
        not_found = is_unsupported(text)

        if expected:
            source_hit = source_match(expected, raw_sources, mode)
            usable_hit = source_match(expected, usable_sources, mode)
            context_correct = source_match(expected, citation_sources, mode)
            answer_citation_correct = source_match(
                expected, answer_citation_sources, mode
            )
            refusal_correct = None
        else:
            source_hit = None
            usable_hit = None
            context_correct = None
            answer_citation_correct = None
            refusal_correct = (not used) and not_found

        keywords = item.get("expected_keywords", [])
        if item.get("answerable", True):
            keyword_hit = all(
                normalize(keyword) in normalize(text) for keyword in keywords
            )
        else:
            keyword_hit = is_unsupported(text)
        latencies.append(elapsed)
        records.append(
            {
                "id": item["id"],
                "type": item.get("type", ""),
                "answerable": item.get("answerable", True),
                "question": item["question"],
                "expected_sources": expected,
                "raw_sources": raw_sources,
                "usable_sources": usable_sources,
                "citation_sources": citation_sources,
                "answer_citation_sources": answer_citation_sources,
                "source_hit": source_hit,
                "usable_hit": usable_hit,
                "context_source_correct": context_correct,
                "answer_citation_correct": answer_citation_correct,
                "refusal_correct": refusal_correct,
                "keyword_hit": keyword_hit,
                "not_found": not_found,
                "answer": text,
                "latency_s": round(elapsed, 3),
            }
        )

    return {
        "cold_start_s": round(cold_start, 3),
        "records": records,
        "latencies": latencies,
    }


def summarize(records: list[dict], latencies: list[float], cold_start: float) -> dict:
    answerable = [record for record in records if record["source_hit"] is not None]
    unanswerable = [record for record in records if record["source_hit"] is None]

    def rate(values, total):
        return round(sum(1 for value in values if value) / total, 3) if total else None

    overall = {
        "count": len(records),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "source_recall": rate([r["source_hit"] for r in answerable], len(answerable)),
        "usable_recall": rate([r["usable_hit"] for r in answerable], len(answerable)),
        "citation_accuracy": rate(
            [r["context_source_correct"] for r in answerable], len(answerable)
        ),
        "answer_citation_accuracy": rate(
            [r["answer_citation_correct"] for r in answerable], len(answerable)
        ),
        "refusal_accuracy": rate(
            [r["refusal_correct"] for r in unanswerable], len(unanswerable)
        ),
        "keyword_accuracy": rate([r["keyword_hit"] for r in records], len(records)),
        "latency_p50": percentile(latencies, 50),
        "latency_p95": percentile(latencies, 95),
        "cold_start_s": cold_start,
    }

    by_type = {}
    for record in records:
        bucket = by_type.setdefault(record["type"], [])
        bucket.append(record)
    type_summary = {}
    for name, items in by_type.items():
        answerable_items = [item for item in items if item["source_hit"] is not None]
        unanswerable_items = [item for item in items if item["source_hit"] is None]
        values = [item["latency_s"] for item in items]
        type_summary[name] = {
            "count": len(items),
            "source_recall": rate(
                [item["source_hit"] for item in answerable_items],
                len(answerable_items),
            ),
            "usable_recall": rate(
                [item["usable_hit"] for item in answerable_items],
                len(answerable_items),
            ),
            "citation_accuracy": rate(
                [item["context_source_correct"] for item in answerable_items],
                len(answerable_items),
            ),
            "answer_citation_accuracy": rate(
                [item["answer_citation_correct"] for item in answerable_items],
                len(answerable_items),
            ),
            "refusal_accuracy": rate(
                [item["refusal_correct"] for item in unanswerable_items],
                len(unanswerable_items),
            ),
            "keyword_accuracy": rate(
                [item["keyword_hit"] for item in items], len(items)
            ),
            "latency_p50": percentile(values, 50),
            "latency_p95": percentile(values, 95),
        }
    return {"overall": overall, "by_type": type_summary}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="批量评测：召回、引用、拒答与延迟")
    parser.add_argument("--corpus", default=str(ROOT / "data" / "eval" / "corpus"))
    parser.add_argument("--questions", default=str(ROOT / "data" / "eval" / "questions.jsonl"))
    parser.add_argument("--data-dir", default=str(ROOT / "data" / "eval_results" / "index"))
    parser.add_argument("--out", default=str(ROOT / "data" / "eval_results"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-score", type=float, default=0.35)
    parser.add_argument("--chunk-size", type=int, default=600)
    parser.add_argument("--overlap", type=int, default=100)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--fresh", action="store_true", help="清空数据目录后重建索引")
    args = parser.parse_args(argv)

    configure_logging("INFO")
    settings, data_dir = build_settings(args)
    if args.fresh:
        shutil.rmtree(data_dir, ignore_errors=True)
    service = KnowledgeBaseService(settings=settings)

    corpus = Path(args.corpus)
    files = [
        path
        for path in sorted(corpus.rglob("*"))
        if path.is_file() and path.suffix.lower() in READERS
    ]
    start = time.perf_counter()
    for path in files:
        service.ingest_file(path)
    ingest_seconds = time.perf_counter() - start

    questions = load_questions(Path(args.questions))
    result = evaluate(service, settings, questions)
    summary = summarize(
        result["records"], result["latencies"], result["cold_start_s"]
    )
    payload = {
        "config": {
            "top_k": settings.top_k,
            "min_score": settings.min_score,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap,
            "embed_model": settings.embed_model,
            "llm_model": settings.ollama_model,
            "backend": settings.llm_backend,
            "temperature": settings.temperature,
        },
        "corpus_files": [path.name for path in files],
        "chunks": service.store.count(),
        "ingest_s": round(ingest_seconds, 3),
        **summary,
        "records": result["records"],
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "eval_raw.jsonl").open("w", encoding="utf-8") as handle:
        for record in result["records"]:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    (out_dir / "eval_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    overall = summary["overall"]
    print(
        f"corpus={len(files)} chunks={payload['chunks']} questions={overall['count']} "
        f"cold_start={overall['cold_start_s']:.2f}s"
    )
    print(
        f"recall={overall['source_recall']} usable={overall['usable_recall']} "
        f"citation={overall['citation_accuracy']} "
        f"answer_citation={overall['answer_citation_accuracy']} "
        f"refusal={overall['refusal_accuracy']} "
        f"keyword={overall['keyword_accuracy']} "
        f"p50={overall['latency_p50']:.2f}s p95={overall['latency_p95']:.2f}s"
    )
    for name, row in summary["by_type"].items():
        print(
            f"{name:<14}{row['count']:>4} rec={row['source_recall']} use={row['usable_recall']} "
            f"cit={row['citation_accuracy']} acit={row['answer_citation_accuracy']} "
            f"ref={row['refusal_accuracy']} kw={row['keyword_accuracy']}"
        )
    print(f"results -> {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
