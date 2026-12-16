from typing import Sequence

import numpy as np

DEFAULT_MODEL = "BAAI/bge-m3"
QUERY_PREFIX_ZH = "为这个句子生成表示以用于检索相关文章："

DIMENSIONS = {
    "bge-m3": 1024,
    "bge-small-zh": 512,
    "bge-base-zh": 768,
    "bge-large-zh": 1024,
}


class Embedder:
    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
        batch_size: int = 16,
        max_seq_length: int = 1024,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(self.model_name, device=self.device)
            model_limit = getattr(model, "max_seq_length", None) or self.max_seq_length
            model.max_seq_length = min(self.max_seq_length, model_limit)
            self._model = model
        return self._model

    @property
    def dimension(self) -> int:
        name = self.model_name.lower()
        for key, dim in DIMENSIONS.items():
            if key in name:
                return dim
        return int(self.model.get_sentence_embedding_dimension())

    @property
    def query_prefix(self) -> str:
        return "" if "m3" in self.model_name.lower() else QUERY_PREFIX_ZH

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return np.asarray(
            self.model.encode(
                list(texts),
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        )

    def encode_query(self, question: str) -> list[float]:
        return self.encode([self.query_prefix + question])[0].tolist()
