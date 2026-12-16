import argparse
import csv
import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app.api.service import KnowledgeBaseService  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.embedder import Embedder  # noqa: E402
from app.core.loaders import READERS  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402
from eval import evaluate, load_questions, summarize  # noqa: E402

CHUNKS = [300, 600, 1000]
MODELS = ["BAAI/bge-m3", "BAAI/bge-small-zh-v1.5"]
TOPKS = [3, 5]


def short_model(name: str) -> str:
    return "bge-m3" if "m3" in name else "bge-small"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="M5 对比矩阵：块大小 x 嵌入模型 x topK")
    parser.add_argument("--corpus", default=str(ROOT / "data" / "eval" / "corpus"))
    parser.add_argument("--questions", default=str(ROOT / "data" / "eval" / "questions.jsonl"))
    parser.add_argument("--work-dir", default=str(ROOT / "data" / "eval_results" / "matrix"))
    parser.add_argument("--out", default=str(ROOT / "docs" / "experiments"))
    parser.add_argument("--min-score", type=float, default=0.35)
    parser.add_argument("--overlap", type=int, default=100, help="固定块间重叠，保证只变块大小")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--only", default="", help="逗号分隔的 config id，只跑指定配置")
    args = parser.parse_args(argv)

    configure_logging("INFO")
    base = get_settings()
    corpus = Path(args.corpus)
    files = [
        path
        for path in sorted(corpus.rglob("*"))
        if path.is_file() and path.suffix.lower() in READERS
    ]
    questions = load_questions(Path(args.questions))
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    embedders = {
        model: Embedder(
            model_name=model,
            device=base.embed_device,
            batch_size=base.embed_batch,
            max_seq_length=base.embed_max_tokens,
        )
        for model in MODELS
    }

    rows = []
    wanted = {item.strip() for item in args.only.split(",") if item.strip()}
    for round_index in range(1, args.rounds + 1):
        for chunk_size in CHUNKS:
            for model in MODELS:
                for top_k in TOPKS:
                    config_id = f"c{chunk_size}-{short_model(model)}-k{top_k}"
                    if wanted and config_id not in wanted:
                        continue
                    data_dir = work_dir / f"r{round_index}" / config_id
                    shutil.rmtree(data_dir, ignore_errors=True)
                    settings = replace(
                        base,
                        data_dir=data_dir,
                        upload_dir=data_dir / "uploads",
                        chroma_dir=data_dir / "chroma",
                        chunk_size=chunk_size,
                        chunk_overlap=args.overlap,
                        embed_model=model,
                        top_k=top_k,
                        min_score=args.min_score,
                        temperature=args.temperature,
                    )
                    service = KnowledgeBaseService(
                        settings=settings, embedder=embedders[model]
                    )
                    start = time.perf_counter()
                    for path in files:
                        service.ingest_file(path)
                    ingest_seconds = time.perf_counter() - start

                    result = evaluate(service, settings, questions)
                    summary = summarize(
                        result["records"], result["latencies"], result["cold_start_s"]
                    )
                    overall = summary["overall"]
                    row = {
                        "config": config_id,
                        "round": round_index,
                        "chunk_size": chunk_size,
                        "chunk_overlap": args.overlap,
                        "embed_model": short_model(model),
                        "top_k": top_k,
                        "temperature": args.temperature,
                        "chunks": service.store.count(),
                        "ingest_s": round(ingest_seconds, 3),
                        "cold_start_s": overall["cold_start_s"],
                        "recall": overall["source_recall"],
                        "usable_recall": overall["usable_recall"],
                        "citation_accuracy": overall["citation_accuracy"],
                        "answer_citation_accuracy": overall["answer_citation_accuracy"],
                        "refusal_accuracy": overall["refusal_accuracy"],
                        "keyword_accuracy": overall["keyword_accuracy"],
                        "latency_p50": overall["latency_p50"],
                        "latency_p95": overall["latency_p95"],
                    }
                    rows.append(row)
                    raw_name = (
                        f"{config_id}-r{round_index}.jsonl"
                        if args.rounds > 1
                        else f"{config_id}.jsonl"
                    )
                    with (raw_dir / raw_name).open("w", encoding="utf-8") as handle:
                        for record in result["records"]:
                            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    print(json.dumps(row, ensure_ascii=False), flush=True)

    if not rows:
        print("无匹配配置，未生成 CSV（请检查 --only 参数）")
        return 1

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "m5_matrix.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    (out_dir / "m5_matrix.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"rows={len(rows)} -> {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
