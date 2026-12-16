from pathlib import Path
from typing import Any, Iterable, Sequence

import chromadb


class EmbeddingMismatchError(RuntimeError):
    pass


class ChromaStore:
    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str = "documents",
        embed_model: str = "",
        dimension: int = 0,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.embed_model = embed_model
        self.dimension = int(dimension or 0)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))

    def _metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {"hnsw:space": "cosine"}
        if self.embed_model:
            metadata["embed_model"] = self.embed_model
        if self.dimension:
            metadata["dim"] = self.dimension
        return metadata

    @property
    def collection(self):
        return self.client.get_or_create_collection(
            self.collection_name,
            metadata=self._metadata(),
        )

    def count(self) -> int:
        return self.collection.count()

    def ensure_compatible(
        self,
        embed_model: str | None = None,
        dimension: int | None = None,
    ) -> None:
        if embed_model is not None:
            self.embed_model = embed_model
        if dimension is not None:
            self.dimension = int(dimension)
        if self.count() == 0:
            try:
                self.client.delete_collection(self.collection_name)
            except ValueError:
                pass
            return

        metadata = self.collection.metadata or {}
        stored_dim = metadata.get("dim")
        stored_model = metadata.get("embed_model")
        if stored_dim is None:
            probe = self.collection.get(limit=1, include=["embeddings"]).get("embeddings")
            if probe is not None and len(probe):
                stored_dim = len(probe[0])
        if stored_dim is not None and self.dimension and int(stored_dim) != self.dimension:
            raise EmbeddingMismatchError(
                f"已有索引维度 {stored_dim} 与当前模型维度 {self.dimension} 不一致，"
                "请执行 python -m app.cli rebuild 或调用 POST /rebuild 重建索引"
            )
        if stored_model and self.embed_model and stored_model != self.embed_model:
            raise EmbeddingMismatchError(
                f"已有索引模型 {stored_model} 与当前模型 {self.embed_model} 不一致，"
                "请执行 python -m app.cli rebuild 或调用 POST /rebuild 重建索引"
            )

    def rebuild(self):
        try:
            self.client.delete_collection(self.collection_name)
        except ValueError:
            pass
        return self.collection

    def indexed_hashes(self) -> dict[str, str]:
        if self.count() == 0:
            return {}
        got = self.collection.get(include=["metadatas"])
        out: dict[str, str] = {}
        for meta in got.get("metadatas") or []:
            if meta and "path" in meta:
                out[str(meta["path"])] = str(meta.get("file_hash", ""))
        return out

    def all_records(self) -> tuple[list[str], list[dict[str, Any]]]:
        if self.count() == 0:
            return [], []
        got = self.collection.get(include=["metadatas"])
        ids = list(got.get("ids") or [])
        metas = [meta or {} for meta in got.get("metadatas") or []]
        return ids, metas

    def indexed_doc_hashes(self) -> dict[str, str]:
        _, metas = self.all_records()
        out: dict[str, str] = {}
        for meta in metas:
            key = meta.get("doc_id") or meta.get("path")
            if key:
                out[str(key)] = str(meta.get("file_hash", ""))
        return out

    def delete_doc(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})

    def update_metadatas(self, ids: Sequence[str], metadatas: Sequence[dict[str, Any]]) -> None:
        self.collection.update(ids=list(ids), metadatas=list(metadatas))

    def delete_paths(self, paths: Iterable[str]) -> None:
        for path in paths:
            self.collection.delete(where={"path": path})

    def ids_for_doc(self, doc_id: str, paths: Iterable[str] = ()) -> list[str]:
        if self.count() == 0:
            return []
        ids, metas = self.all_records()
        targets = {str(path) for path in paths if path}
        found: list[str] = []
        for record_id, meta in zip(ids, metas):
            same_doc = meta.get("doc_id") == doc_id
            same_path = meta.get("path") is not None and str(meta.get("path")) in targets
            if same_doc or same_path:
                found.append(record_id)
        return found

    def delete_ids(self, ids: Sequence[str], batch_size: int = 500) -> None:
        values = list(ids)
        for start in range(0, len(values), batch_size):
            self.collection.delete(ids=values[start : start + batch_size])

    def add(
        self,
        ids: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        documents: Sequence[str],
        metadatas: Sequence[dict[str, Any]],
        batch_size: int = 500,
    ) -> None:
        for start in range(0, len(ids), batch_size):
            end = start + batch_size
            self.collection.add(
                ids=list(ids[start:end]),
                embeddings=[list(e) for e in embeddings[start:end]],
                documents=list(documents[start:end]),
                metadatas=list(metadatas[start:end]),
            )

    def query(
        self,
        query_embedding: Sequence[float],
        top_k: int,
        where: dict[str, Any] | None = None,
    ) -> dict[str, list[Any]]:
        result = self.collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return {
            "documents": (result.get("documents") or [[]])[0],
            "metadatas": (result.get("metadatas") or [[]])[0],
            "distances": (result.get("distances") or [[]])[0],
        }
