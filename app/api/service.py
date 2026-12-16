import hashlib
import shutil
from dataclasses import replace
from pathlib import Path

from app.core.chain import generate_answer
from app.core.config import Settings, get_settings
from app.core.embedder import Embedder
from app.core.formatting import clean_unsupported_answer, is_unsupported
from app.core.loaders import READERS, load_document
from app.core.llm import build_backend
from app.core.retriever import Retriever
from app.core.schema import IngestResult, Retrieved
from app.core.splitter import split_documents
from app.core.store import ChromaStore


def file_hash(path: str | Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


class KnowledgeBaseService:
    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        store: ChromaStore | None = None,
        verify: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.upload_dir.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder or Embedder(
            model_name=self.settings.embed_model,
            device=self.settings.embed_device,
            batch_size=self.settings.embed_batch,
            max_seq_length=self.settings.embed_max_tokens,
        )
        self.store = store or ChromaStore(
            self.settings.chroma_dir,
            self.settings.collection,
            embed_model=self.embedder.model_name,
            dimension=self.embedder.dimension,
        )
        if verify:
            self.store.ensure_compatible(self.embedder.model_name, self.embedder.dimension)
        self.retriever = Retriever(
            self.embedder,
            self.store,
            self.settings.top_k,
            self.settings.min_score,
        )
        self._backend = None

    @property
    def backend(self):
        if self._backend is None:
            self._backend = build_backend(self.settings)
        return self._backend

    def _is_under_data_dir(self, path: Path) -> bool:
        try:
            path.resolve().relative_to(self.settings.data_dir.resolve())
            return True
        except ValueError:
            return False

    def _relative_path(self, path: Path) -> str:
        resolved = path.resolve()
        if self._is_under_data_dir(resolved):
            return resolved.relative_to(self.settings.data_dir.resolve()).as_posix()
        return resolved.as_posix()

    def _resolve_path(self, relative: str) -> Path:
        path = Path(relative)
        if path.is_absolute():
            return path
        return self.settings.data_dir / path

    @staticmethod
    def _doc_id(relative: str) -> str:
        return hashlib.md5(relative.encode("utf-8")).hexdigest()

    def _copy_to_uploads(self, source: Path) -> Path:
        source = source.resolve()
        upload_dir = self.settings.upload_dir.resolve()
        if source.parent == upload_dir:
            return source
        upload_dir.mkdir(parents=True, exist_ok=True)
        digest = file_hash(source)
        target = upload_dir / source.name
        counter = 1
        while target.exists() and file_hash(target) != digest:
            target = upload_dir / f"{source.stem}_{counter}{source.suffix}"
            counter += 1
        if not target.exists():
            shutil.copy2(source, target)
        return target

    def save_upload(self, filename: str, data: bytes) -> Path:
        name = Path(filename).name or "upload"
        stem = Path(name).stem or "upload"
        suffix = Path(name).suffix
        upload_dir = self.settings.upload_dir
        upload_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.md5(data).hexdigest()
        target = upload_dir / name
        counter = 1
        while target.exists() and file_hash(target) != digest:
            target = upload_dir / f"{stem}_{counter}{suffix}"
            counter += 1
        if not target.exists():
            target.write_bytes(data)
        return target

    def discard_upload(self, path: str | Path, data: bytes) -> bool:
        path = Path(path)
        if not path.exists():
            return False
        if file_hash(path) != hashlib.md5(data).hexdigest():
            return False
        doc_id = self._doc_id(self._relative_path(path))
        if doc_id in self.store.indexed_doc_hashes():
            return False
        path.unlink()
        return True

    def apply_settings(self, **changes) -> Settings:
        self.settings = replace(self.settings, **changes)
        self.retriever.top_k = self.settings.top_k
        self.retriever.min_score = self.settings.min_score
        self._backend = None
        return self.settings

    def _build_ingest_payload(
        self,
        source: Path,
        relative: str,
        doc_id: str,
        digest: str,
    ):
        documents = load_document(source)
        chunks = split_documents(
            documents,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        if not chunks:
            return None

        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict] = []
        for index, chunk in enumerate(chunks):
            page = int(chunk.metadata.get("page", 0) or 0)
            ids.append(hashlib.md5(f"{doc_id}#{index}#{digest}".encode("utf-8")).hexdigest())
            texts.append(chunk.page_content)
            metadatas.append(
                {
                    "doc_id": doc_id,
                    "file": source.name,
                    "path": relative,
                    "chunk": index,
                    "page": page,
                    "file_hash": digest,
                }
            )

        embeddings = self.embedder.encode(texts)
        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()
        return ids, embeddings, texts, metadatas

    def ingest_file(self, path: str | Path, copy: bool = True) -> IngestResult:
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(str(source))
        if copy:
            source = self._copy_to_uploads(source)
        relative = self._relative_path(source)
        doc_id = self._doc_id(relative)
        digest = file_hash(source)

        hashes = self.store.indexed_doc_hashes()
        if hashes.get(doc_id) == digest or hashes.get(relative) == digest:
            return IngestResult(source=source.name, chunks=0, skipped=True, reason="文件未变化")

        payload = self._build_ingest_payload(source, relative, doc_id, digest)
        if payload is None:
            return IngestResult(source=source.name, chunks=0, skipped=True, reason="切分后为空")
        ids, embeddings, texts, metadatas = payload
        old_ids = self.store.ids_for_doc(doc_id, [relative, str(source)])
        self.store.add(ids, embeddings, texts, metadatas)
        new_ids = set(ids)
        obsolete = [record_id for record_id in old_ids if record_id not in new_ids]
        if obsolete:
            self.store.delete_ids(obsolete)
        return IngestResult(source=source.name, chunks=len(ids))

    def _group_documents(self) -> dict[str, dict]:
        _, metas = self.store.all_records()
        grouped: dict[str, dict] = {}
        for meta in metas:
            key = meta.get("doc_id") or meta.get("path")
            if not key:
                continue
            item = grouped.setdefault(
                str(key),
                {
                    "doc_id": str(meta.get("doc_id", "")),
                    "path": str(meta.get("path", "")),
                    "file": str(meta.get("file", "")),
                    "file_hash": str(meta.get("file_hash", "")),
                    "chunks": 0,
                },
            )
            item["chunks"] += 1
        return grouped

    def list_documents(self) -> list[dict]:
        documents = []
        for item in self._group_documents().values():
            path = self._resolve_path(item["path"]) if item["path"] else None
            documents.append({**item, "exists": bool(path and path.exists())})
        return sorted(documents, key=lambda item: item["file"])

    def remove_document(self, doc_id: str, delete_file: bool = False) -> bool:
        documents = self._group_documents()
        if doc_id not in documents:
            return False
        path = self._resolve_path(documents[doc_id]["path"])
        self.store.delete_doc(doc_id)
        if delete_file and path.exists() and self._is_under_data_dir(path):
            path.unlink()
        return True

    def _migrate_legacy(self) -> int:
        ids, metas = self.store.all_records()
        updates: list[tuple[str, dict]] = []
        migrated: set[str] = set()
        for record_id, meta in zip(ids, metas):
            if meta.get("doc_id") or not meta.get("path"):
                continue
            path = Path(str(meta["path"]))
            if not path.exists():
                continue
            if not self._is_under_data_dir(path):
                path = self._copy_to_uploads(path)
            relative = self._relative_path(path)
            doc_id = self._doc_id(relative)
            new_meta = dict(meta)
            new_meta["doc_id"] = doc_id
            new_meta["path"] = relative
            new_meta["file"] = path.name
            updates.append((record_id, new_meta))
            migrated.add(doc_id)
        if updates:
            self.store.update_metadatas([item[0] for item in updates], [item[1] for item in updates])
        return len(migrated)

    def reconcile(self) -> dict:
        migrated = self._migrate_legacy()
        removed = 0
        for key, item in list(self._group_documents().items()):
            path = self._resolve_path(item["path"]) if item["path"] else None
            if path and path.exists():
                continue
            if item["doc_id"]:
                self.store.delete_doc(item["doc_id"])
            elif item["path"]:
                self.store.delete_paths([item["path"]])
            removed += 1
        remaining = len(self._group_documents())
        return {"migrated": migrated, "removed": removed, "remaining": remaining}

    def rebuild(self) -> dict:
        files = sorted(
            path
            for path in self.settings.upload_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in READERS
        )
        total_chunks = 0
        errors: list[dict] = []
        staged: list[tuple] = []
        for path in files:
            try:
                relative = self._relative_path(path)
                doc_id = self._doc_id(relative)
                digest = file_hash(path)
                payload = self._build_ingest_payload(path, relative, doc_id, digest)
                if payload is None:
                    errors.append({"file": path.name, "reason": "切分后为空"})
                    continue
                ids, embeddings, texts, metadatas = payload
                staged.append((ids, embeddings, texts, metadatas))
                total_chunks += len(ids)
            except Exception as exc:
                errors.append({"file": path.name, "reason": str(exc)})
        if files and not staged:
            return {
                "files": len(files),
                "indexed": 0,
                "chunks": 0,
                "errors": errors,
            }
        self.store.rebuild()
        for ids, embeddings, texts, metadatas in staged:
            self.store.add(ids, embeddings, texts, metadatas)
        return {
            "files": len(files),
            "indexed": len(staged),
            "chunks": total_chunks,
            "errors": errors,
        }

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[Retrieved]:
        return self.retriever.retrieve(question, top_k, min_score)

    def ask(
        self,
        question: str,
        history: list[dict] | None = None,
        top_k: int | None = None,
        min_score: float | None = None,
        stream: bool = False,
    ) -> tuple[str | object, list[Retrieved]]:
        chunks = self.retrieve(question, top_k, min_score)
        budget = self.settings.prompt_budget_chars
        if budget <= 0:
            budget = max(512, self.settings.num_ctx - self.settings.max_output_tokens)
        answer, used_chunks = generate_answer(
            self.backend,
            question,
            chunks,
            history=history,
            stream=stream,
            max_history_turns=self.settings.history_max_turns,
            max_history_chars=self.settings.history_max_chars,
            prompt_budget_chars=budget,
            return_chunks=True,
        )
        if isinstance(answer, str) and is_unsupported(answer):
            answer = clean_unsupported_answer(answer)
            used_chunks = []
        return answer, used_chunks
