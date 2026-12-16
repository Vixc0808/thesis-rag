import json
import re
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.service import KnowledgeBaseService
from app.core.formatting import (
    clean_unsupported_answer,
    extract_citation_indices,
    is_unsupported,
    location_label,
)
from app.core.loaders import EmptyDocumentError, UnsupportedFormatError
from app.core.llm import LLMError, list_models
from app.core.logging import configure_logging
from app.core.store import EmbeddingMismatchError

configure_logging()

app = FastAPI(title="私有文档知识库问答系统", version="0.2.0")

ALLOWED_SUFFIXES = {".pdf", ".docx", ".md", ".txt"}
LLM_STATUS = {
    "model_missing": 503,
    "ollama_unavailable": 503,
    "timeout": 504,
    "http_error": 502,
    "cloud_not_configured": 400,
    "cloud_auth": 401,
    "cloud_rate_limit": 429,
    "cloud_timeout": 504,
    "cloud_unreachable": 503,
    "cloud_error": 502,
    "unknown_backend": 400,
}

_service: KnowledgeBaseService | None = None


def get_service() -> KnowledgeBaseService:
    global _service
    if _service is None:
        _service = KnowledgeBaseService()
    return _service


def get_service_unverified() -> KnowledgeBaseService:
    return KnowledgeBaseService(verify=False)


def error_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": code, "message": message})


HTTP_ERROR_CODES = {
    400: "bad_request",
    404: "not_found",
    409: "conflict",
    413: "payload_too_large",
    415: "unsupported_format",
    422: "validation_error",
}


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request, exc):
    code = HTTP_ERROR_CODES.get(exc.status_code, f"http_{exc.status_code}")
    message = exc.detail if isinstance(exc.detail, str) else str(exc.detail)
    return error_response(exc.status_code, code, message)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    parts = []
    for item in exc.errors()[:3]:
        location = ".".join(str(part) for part in item.get("loc", []))
        parts.append(f"{location}: {item.get('msg', '')}")
    return error_response(422, "validation_error", "; ".join(parts))


@app.exception_handler(EmbeddingMismatchError)
async def embedding_mismatch_handler(request, exc):
    return error_response(409, "embedding_mismatch", str(exc))


@app.exception_handler(FileNotFoundError)
async def file_not_found_handler(request, exc):
    return error_response(404, "file_not_found", str(exc))


@app.exception_handler(UnsupportedFormatError)
async def unsupported_format_handler(request, exc):
    return error_response(415, "unsupported_format", str(exc))


@app.exception_handler(EmptyDocumentError)
async def empty_document_handler(request, exc):
    return error_response(422, "empty_document", str(exc))


@app.exception_handler(LLMError)
async def llm_error_handler(request, exc):
    status = LLM_STATUS.get(getattr(exc, "code", ""), 500)
    return error_response(status, getattr(exc, "code", "llm_error"), str(exc))


def citation_item(index: int, chunk) -> dict:
    return {
        "index": index,
        "file": chunk.source,
        "path": chunk.path,
        "page": chunk.page,
        "chunk": chunk.chunk_index,
        "location": location_label(chunk.page, chunk.chunk_index),
        "score": round(chunk.score, 4),
        "distance": round(chunk.distance, 4),
    }


def split_citation_groups(
    answer: str, chunks: list, unsupported: bool = False
) -> tuple[list[dict], list[dict]]:
    """返回（答案实际引用的 citations，送入模型的全部 context_sources）。"""
    if unsupported:
        return [], []
    context_sources = [citation_item(index, chunk) for index, chunk in enumerate(chunks, 1)]
    by_index = {item["index"]: item for item in context_sources}
    citations: list[dict] = []
    seen: set[int] = set()
    for number in extract_citation_indices(answer):
        item = by_index.get(number)
        if item is not None and number not in seen:
            seen.add(number)
            citations.append(item)
    return citations, context_sources


def sanitize_filename(name: str) -> str:
    name = Path(name or "").name.strip()
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)
    name = name.strip(" .")
    if not name:
        return "upload"
    stem = Path(name).stem[:100] or "upload"
    return stem + Path(name).suffix


def settings_payload(settings) -> dict:
    return {
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "top_k": settings.top_k,
        "min_score": settings.min_score,
        "embed_model": settings.embed_model,
        "embed_device": settings.embed_device,
        "embed_max_tokens": settings.embed_max_tokens,
        "llm_backend": settings.llm_backend,
        "ollama_model": settings.ollama_model,
        "num_ctx": settings.num_ctx,
        "history_max_turns": settings.history_max_turns,
        "history_max_chars": settings.history_max_chars,
        "prompt_budget_chars": settings.prompt_budget_chars,
        "max_upload_mb": settings.max_upload_mb,
        "cloud_enabled": bool(settings.cloud_api_key),
    }


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    history: list[ChatMessage] = Field(default_factory=list)
    top_k: int | None = Field(default=None, gt=0)
    min_score: float | None = Field(default=None, ge=0, le=1)
    stream: bool = False


class SettingsUpdate(BaseModel):
    top_k: int | None = Field(default=None, gt=0)
    min_score: float | None = Field(default=None, ge=0, le=1)
    llm_backend: str | None = None
    ollama_model: str | None = None
    cloud_api_key: str | None = None


@app.get("/health")
def health(service: KnowledgeBaseService = Depends(get_service_unverified)) -> dict:
    settings = service.settings
    reasons: list[str] = []
    ollama = {"reachable": False, "model_present": False}
    if settings.llm_backend == "ollama":
        try:
            names = list_models(settings.ollama_base_url)
            ollama["reachable"] = True
            model = settings.ollama_model
            ollama["model_present"] = any(
                name == model or name.startswith(model + ":") for name in names
            )
            if not ollama["model_present"]:
                reasons.append("model_missing")
        except Exception:
            reasons.append("ollama_unavailable")
    elif not settings.cloud_api_key:
        reasons.append("cloud_not_configured")

    count = service.store.count()
    metadata = service.store.collection.metadata or {}
    stored_dim = metadata.get("dim")
    if stored_dim is None and count > 0:
        probe = service.store.collection.get(limit=1, include=["embeddings"]).get("embeddings")
        if probe is not None and len(probe):
            stored_dim = len(probe[0])
    stored_model = metadata.get("embed_model")
    expected_dim = service.embedder.dimension
    expected_model = service.embedder.model_name
    collection = {
        "count": count,
        "dim": stored_dim,
        "expected_dim": expected_dim,
        "model": stored_model,
        "expected_model": expected_model,
    }
    if stored_dim is not None and int(stored_dim) != expected_dim:
        reasons.append("embedding_dim_mismatch")
    if stored_model and expected_model and stored_model != expected_model:
        reasons.append("embedding_model_mismatch")

    return {
        "status": "ok" if not reasons else "degraded",
        "reasons": reasons,
        "ollama": ollama,
        "collection": collection,
        "llm_backend": settings.llm_backend,
        "ollama_model": settings.ollama_model,
        "embed_model": settings.embed_model,
    }


@app.get("/documents")
def list_documents(service: KnowledgeBaseService = Depends(get_service)) -> list[dict]:
    return service.list_documents()


@app.post("/documents")
async def upload_document(
    file: UploadFile = File(...),
    service: KnowledgeBaseService = Depends(get_service),
) -> dict:
    filename = sanitize_filename(file.filename or "")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise UnsupportedFormatError(f"不支持的文件类型: {suffix or '无扩展名'}")
    limit = service.settings.max_upload_mb * 1024 * 1024
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(
            status_code=413,
            detail=f"文件超过 {service.settings.max_upload_mb}MB 限制",
        )
    target = await run_in_threadpool(service.save_upload, filename, data)
    try:
        result = await run_in_threadpool(service.ingest_file, target, False)
    except Exception:
        await run_in_threadpool(service.discard_upload, target, data)
        raise
    return {
        "source": result.source,
        "chunks": result.chunks,
        "skipped": result.skipped,
        "reason": result.reason,
    }


@app.delete("/documents/{doc_id}")
def delete_document(
    doc_id: str,
    delete_file: bool = False,
    service: KnowledgeBaseService = Depends(get_service),
) -> dict:
    if not service.remove_document(doc_id, delete_file=delete_file):
        raise HTTPException(status_code=404, detail="doc_id 不存在")
    return {"deleted": True, "doc_id": doc_id}


@app.post("/chat")
def chat(payload: ChatRequest, service: KnowledgeBaseService = Depends(get_service)):
    history = [item.model_dump() for item in payload.history]
    answer, chunks = service.ask(
        payload.question,
        history=history,
        top_k=payload.top_k,
        min_score=payload.min_score,
        stream=payload.stream,
    )
    if payload.stream:

        def events():
            pieces: list[str] = []
            try:
                for piece in answer:
                    pieces.append(piece)
                    yield f"data: {json.dumps({'delta': piece}, ensure_ascii=False)}\n\n"
            except LLMError as exc:
                payload_error = {
                    "error": getattr(exc, "code", "llm_error"),
                    "message": str(exc),
                    "done": True,
                }
                yield f"data: {json.dumps(payload_error, ensure_ascii=False)}\n\n"
                return
            full_text = "".join(pieces)
            unsupported = is_unsupported(full_text)
            final_citations, context_sources = split_citation_groups(
                full_text, chunks, unsupported
            )
            final_answer = clean_unsupported_answer(full_text) if unsupported else full_text
            payload_done = {
                "done": True,
                "answer": final_answer,
                "citations": final_citations,
                "context_sources": context_sources,
                "unsupported": unsupported,
            }
            yield f"data: {json.dumps(payload_done, ensure_ascii=False)}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    unsupported = is_unsupported(answer)
    citations, context_sources = split_citation_groups(answer, chunks, unsupported)
    return {"answer": answer, "citations": citations, "context_sources": context_sources}


@app.post("/rebuild")
def rebuild(service: KnowledgeBaseService = Depends(get_service_unverified)) -> dict:
    global _service
    result = service.rebuild()
    _service = None
    return result


@app.post("/reconcile")
def reconcile(service: KnowledgeBaseService = Depends(get_service_unverified)) -> dict:
    global _service
    result = service.reconcile()
    _service = None
    return result


@app.get("/settings")
def read_settings(service: KnowledgeBaseService = Depends(get_service)) -> dict:
    return settings_payload(service.settings)


@app.put("/settings")
def update_settings(
    payload: SettingsUpdate,
    service: KnowledgeBaseService = Depends(get_service),
) -> dict:
    changes = payload.model_dump(exclude_none=True)
    backend = changes.get("llm_backend")
    if backend is not None and backend not in {"ollama", "cloud"}:
        raise HTTPException(status_code=400, detail="llm_backend 只能是 ollama 或 cloud")
    if backend == "cloud":
        key = changes.get("cloud_api_key") or service.settings.cloud_api_key
        if not key:
            raise HTTPException(status_code=400, detail="切换到云端 API 需要提供 cloud_api_key")
    settings = service.apply_settings(**changes)
    return settings_payload(settings)
