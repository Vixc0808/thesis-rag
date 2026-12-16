import logging

from app.core.embedder import Embedder
from app.core.schema import Retrieved
from app.core.store import ChromaStore

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: ChromaStore,
        top_k: int = 5,
        min_score: float = 0.0,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.min_score = min_score

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[Retrieved]:
        k = self.top_k if top_k is None else int(top_k)
        if k < 1:
            raise ValueError("top_k 必须是正整数")
        threshold = self.min_score if min_score is None else min_score
        if self.store.count() == 0:
            return []
        embedding = self.embedder.encode_query(question)
        result = self.store.query(embedding, k)
        items: list[Retrieved] = []
        for text, meta, distance in zip(
            result["documents"], result["metadatas"], result["distances"]
        ):
            meta = meta or {}
            dist = float(distance)
            items.append(
                Retrieved(
                    text=text,
                    source=str(meta.get("file", "")),
                    path=str(meta.get("path", "")),
                    chunk_index=int(meta.get("chunk", 0)),
                    page=int(meta.get("page", 0)),
                    distance=dist,
                    score=1.0 - dist,
                )
            )
        if threshold > 0:
            kept = []
            for item in items:
                if item.score >= threshold:
                    kept.append(item)
                else:
                    logger.info(
                        "阈值过滤: source=%s score=%.4f threshold=%.4f",
                        item.source,
                        item.score,
                        threshold,
                    )
            items = kept
        return items
