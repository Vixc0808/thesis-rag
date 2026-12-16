import argparse
import json
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.api.service import KnowledgeBaseService  # noqa: E402
from app.core.config import get_settings  # noqa: E402
from app.core.embedder import Embedder  # noqa: E402
from app.core.logging import configure_logging  # noqa: E402


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round((p / 100) * (len(ordered) - 1))))
    return ordered[index]


def make_docs(target: Path, count: int) -> list[Path]:
    target.mkdir(parents=True, exist_ok=True)
    files = []
    for index in range(1, count + 1):
        path = target / f"项目{index}.md"
        lines = [f"# 项目{index} 说明", ""]
        lines.append(f"项目{index}的负责人是成员{index}，当前状态正常。")
        lines.append(f"项目{index}使用编号 DEV-{index:03d}，每两周发布一次。")
        for section in range(1, 5):
            lines.append(
                f"第 {section} 部分：项目{index}的第 {section} 项工作由成员{index}跟进，"
                f"目标是完成模块 {index}-{section} 的测试与上线。"
            )
        path.write_text("\n".join(lines), encoding="utf-8")
        files.append(path)
    return files


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="性能基线：入库、检索、生成、端到端")
    parser.add_argument("--scales", default="1,5,20")
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--data-root", default=str(ROOT / "data" / "eval_results" / "perf_index"))
    parser.add_argument("--out", default=str(ROOT / "data" / "eval_results"))
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args(argv)

    configure_logging("INFO")
    scales = [int(item) for item in args.scales.split(",") if item.strip()]
    base = get_settings()
    embedder = Embedder(
        model_name=base.embed_model,
        device=base.embed_device,
        batch_size=base.embed_batch,
        max_seq_length=base.embed_max_tokens,
    )
    results = {"scales": [], "generation": [], "e2e": []}

    for round_index in range(1, args.rounds + 1):
        largest = None
        for scale in scales:
            data_dir = Path(args.data_root) / f"r{round_index}-n{scale}"
            shutil.rmtree(data_dir, ignore_errors=True)
            settings = replace(
                base,
                data_dir=data_dir,
                upload_dir=data_dir / "uploads",
                chroma_dir=data_dir / "chroma",
                top_k=args.top_k,
                min_score=0.35,
            )
            service = KnowledgeBaseService(settings=settings, embedder=embedder)
            docs = make_docs(data_dir / "corpus", scale)

            start = time.perf_counter()
            for doc in docs:
                service.ingest_file(doc)
            ingest_seconds = time.perf_counter() - start

            retrieval = []
            for index in range(20):
                question = f"项目{index % scale + 1}的负责人是谁？"
                tick = time.perf_counter()
                service.retrieve(question, top_k=args.top_k, min_score=0.0)
                retrieval.append(time.perf_counter() - tick)

            results["scales"].append(
                {
                    "round": round_index,
                    "docs": scale,
                    "chunks": service.store.count(),
                    "ingest_s": round(ingest_seconds, 3),
                    "ingest_per_doc_s": round(ingest_seconds / scale, 3),
                    "retrieve_p50_s": round(percentile(retrieval, 50), 4),
                    "retrieve_p95_s": round(percentile(retrieval, 95), 4),
                }
            )
            largest = service

        backend = largest.backend
        prompts = [
            "用一句话说明什么是检索增强生成。",
            "用三点概括本地部署大模型的优势。",
            "解释向量检索的基本流程。",
        ]
        for prompt in prompts:
            started = time.perf_counter()
            first = None
            text = ""
            for piece in backend.stream([{"role": "user", "content": prompt}]):
                if first is None:
                    first = time.perf_counter()
                text += piece
            total = time.perf_counter() - started
            results["generation"].append(
                {
                    "round": round_index,
                    "prompt": prompt,
                    "ttft_s": round((first or started) - started, 3),
                    "total_s": round(total, 3),
                    "chars": len(text),
                }
            )

        questions = [
            "项目1的负责人是谁？",
            "项目2使用什么编号？",
            "项目3多久发布一次？",
        ]
        for question in questions:
            tick = time.perf_counter()
            largest.ask(question)
            results["e2e"].append(
                {
                    "round": round_index,
                    "question": question,
                    "latency_s": round(time.perf_counter() - tick, 3),
                }
            )

    summary = {
        "config": {
            "top_k": args.top_k,
            "embed_model": base.embed_model,
            "llm_model": base.ollama_model,
        },
        "scales": results["scales"],
        "generation": results["generation"],
        "e2e": results["e2e"],
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "perf_results.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(f"{'round':>5}{'docs':>6}{'chunks':>8}{'ingest_s':>10}{'per_doc':>9}{'ret_p50':>9}{'ret_p95':>9}")
    for row in results["scales"]:
        print(
            f"{row['round']:>5}{row['docs']:>6}{row['chunks']:>8}"
            f"{row['ingest_s']:>10.2f}{row['ingest_per_doc_s']:>9.2f}"
            f"{row['retrieve_p50_s']:>9.3f}{row['retrieve_p95_s']:>9.3f}"
        )
    ttfts = [item["ttft_s"] for item in results["generation"]]
    totals = [item["total_s"] for item in results["generation"]]
    e2e = [item["latency_s"] for item in results["e2e"]]
    print(
        f"generation ttft p50={percentile(ttfts, 50):.2f}s p95={percentile(ttfts, 95):.2f}s "
        f"total p50={percentile(totals, 50):.2f}s"
    )
    print(
        f"e2e p50={percentile(e2e, 50):.2f}s p95={percentile(e2e, 95):.2f}s"
    )
    print(f"results -> {out_dir / 'perf_results.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
