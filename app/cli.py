import argparse
import json
import sys

from app.api.service import KnowledgeBaseService
from app.core.formatting import extract_citation_indices, location_label
from app.core.loaders import EmptyDocumentError, UnsupportedFormatError
from app.core.llm import LLMError
from app.core.logging import configure_logging
from app.core.store import EmbeddingMismatchError


def build_service(verify: bool = True) -> KnowledgeBaseService:
    return KnowledgeBaseService(verify=verify)


def _location(item) -> str:
    return location_label(item.page, item.chunk_index)


def _citation_item(index: int, chunk) -> dict:
    return {
        "index": index,
        "file": chunk.source,
        "path": chunk.path,
        "page": chunk.page,
        "chunk": chunk.chunk_index,
        "location": _location(chunk),
        "score": round(chunk.score, 4),
        "distance": round(chunk.distance, 4),
    }


def _split_citations(answer: str, chunks) -> tuple[list[dict], list[dict]]:
    context_sources = [
        _citation_item(index, chunk) for index, chunk in enumerate(chunks, 1)
    ]
    by_index = {item["index"]: item for item in context_sources}
    citations: list[dict] = []
    seen: set[int] = set()
    for number in extract_citation_indices(answer):
        item = by_index.get(number)
        if item is not None and number not in seen:
            seen.add(number)
            citations.append(item)
    return citations, context_sources


def cmd_ingest(service: KnowledgeBaseService, args) -> int:
    for raw in args.paths:
        result = service.ingest_file(raw, copy=not args.no_copy)
        status = "跳过" if result.skipped else "入库"
        detail = f"，{result.reason}" if result.reason else ""
        print(f"{status}: {result.source}，片段 {result.chunks}{detail}")
    return 0


def cmd_query(service: KnowledgeBaseService, args) -> int:
    answer, chunks = service.ask(
        args.question,
        top_k=args.top_k,
        min_score=args.min_score,
    )
    citations, context_sources = _split_citations(answer, chunks)
    if args.json:
        payload = {
            "answer": answer,
            "citations": citations,
            "context_sources": context_sources,
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(answer)
    if citations:
        print("\n引用出处:")
        for item in citations:
            print(f"[{item['index']}] {item['file']} {item['location']}  score={item['score']:.4f}")
    elif context_sources:
        print("\n参考片段（回答未标注引用出处）:")
        for item in context_sources:
            print(f"[{item['index']}] {item['file']} {item['location']}  score={item['score']:.4f}")
    return 0


def cmd_list(service: KnowledgeBaseService, args) -> int:
    documents = service.list_documents()
    if args.json:
        print(json.dumps(documents, ensure_ascii=False, indent=2))
        return 0
    if not documents:
        print("知识库为空")
        return 0
    for document in documents:
        state = "存在" if document["exists"] else "缺失"
        print(
            f"{document['doc_id']}  {document['file']}  "
            f"片段 {document['chunks']}  {state}  {document['path']}"
        )
    return 0


def cmd_remove(service: KnowledgeBaseService, args) -> int:
    documents = service.list_documents()
    target = args.doc_id
    exact = [item for item in documents if item["doc_id"] == target]
    if exact:
        doc_id = target
    else:
        matches = [item for item in documents if item["doc_id"].startswith(target)]
        if not matches:
            print("未找到")
            return 1
        if len(matches) > 1:
            print("doc_id 前缀不唯一，候选：")
            for item in matches:
                print(f"  {item['doc_id']}  {item['file']}")
            return 1
        doc_id = matches[0]["doc_id"]
    removed = service.remove_document(doc_id, delete_file=args.delete_file)
    print("已删除" if removed else "未找到")
    return 0 if removed else 1


def cmd_rebuild(service: KnowledgeBaseService, args) -> int:
    print(json.dumps(service.rebuild(), ensure_ascii=False))
    return 0


def cmd_reconcile(service: KnowledgeBaseService, args) -> int:
    print(json.dumps(service.reconcile(), ensure_ascii=False))
    return 0


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"需要整数: {value}") from exc
    if number < 1:
        raise argparse.ArgumentTypeError("--top-k 必须是正整数")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="thesis-rag",
        description="私有文档知识库问答系统 CLI",
    )
    parser.add_argument("--log-level", default="INFO")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="导入文件")
    ingest.add_argument("paths", nargs="+")
    ingest.add_argument("--no-copy", action="store_true", help="不复制到 data/uploads")

    query = subparsers.add_parser("query", help="提问")
    query.add_argument("question")
    query.add_argument("--top-k", type=_positive_int, default=None, help="检索片段数，必须 ≥ 1")
    query.add_argument("--min-score", type=float, default=None)
    query.add_argument("--json", action="store_true")

    listing = subparsers.add_parser("list", help="列出知识库文档")
    listing.add_argument("--json", action="store_true")

    remove = subparsers.add_parser("remove", help="按 doc_id 删除")
    remove.add_argument("doc_id")
    remove.add_argument("--delete-file", action="store_true")

    subparsers.add_parser("rebuild", help="清空并按 uploads 重建索引")
    subparsers.add_parser("reconcile", help="迁移旧索引并清理磁盘已删文件")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging(args.log_level)
    handlers = {
        "ingest": cmd_ingest,
        "query": cmd_query,
        "list": cmd_list,
        "remove": cmd_remove,
        "rebuild": cmd_rebuild,
        "reconcile": cmd_reconcile,
    }
    try:
        service = build_service(verify=args.command not in {"rebuild", "reconcile"})
        return handlers[args.command](service, args)
    except (
        FileNotFoundError,
        UnsupportedFormatError,
        EmptyDocumentError,
        EmbeddingMismatchError,
        LLMError,
    ) as exc:
        print(f"错误: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
