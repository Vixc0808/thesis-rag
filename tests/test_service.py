from app.api.service import KnowledgeBaseService
from app.core.store import ChromaStore


class FakeEmbedder:
    dimension = 3
    model_name = "fake"

    def encode_query(self, question: str) -> list[float]:
        return [1.0, 0.0, 0.0]

    def encode(self, texts):
        return [[1.0, 0.0, 0.0] for _ in texts]


class FakeBackend:
    def chat(self, messages, stream=False):
        return "答案"


class NotFoundBackend:
    def chat(self, messages, stream=False):
        return (
            "根据提供的资料，陆知行表现突出。资料中没有明确提到是否满足保研条件，"
            "通常还需要参考学校政策。出处：[1] a.md 第 1 段"
        )


def test_high_threshold_returns_not_mentioned(tmp_path, monkeypatch):
    monkeypatch.setenv("KB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KB_MIN_SCORE", "0.99")

    store = ChromaStore(
        tmp_path / "chroma",
        "documents",
        embed_model="fake",
        dimension=3,
    )
    store.add(
        ids=["b"],
        embeddings=[[0.0, 1.0, 0.0]],
        documents=["弱相关内容"],
        metadatas=[
            {"file": "b.md", "path": "b.md", "chunk": 0, "page": 0, "file_hash": "1"}
        ],
    )

    service = KnowledgeBaseService(embedder=FakeEmbedder(), store=store)
    answer, chunks = service.ask("问题")
    assert chunks == []
    assert answer == "资料未提及。"


def test_ask_returns_only_used_chunks(tmp_path, monkeypatch):
    monkeypatch.setenv("KB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KB_MIN_SCORE", "0")
    monkeypatch.setenv("KB_PROMPT_BUDGET", "1200")

    store = ChromaStore(
        tmp_path / "chroma",
        "documents",
        embed_model="fake",
        dimension=3,
    )
    store.add(
        ids=["a", "b", "c"],
        embeddings=[[1.0, 0.0, 0.0] for _ in range(3)],
        documents=["内" * 1000 for _ in range(3)],
        metadatas=[
            {"file": f"{name}.md", "path": f"{name}.md", "chunk": index, "page": 0, "file_hash": name}
            for index, name in enumerate(["a", "b", "c"])
        ],
    )

    service = KnowledgeBaseService(embedder=FakeEmbedder(), store=store)
    service._backend = FakeBackend()
    answer, used = service.ask("问题")
    assert answer == "答案"
    assert len(used) == 1


def test_unsupported_answer_drops_citations(tmp_path, monkeypatch):
    monkeypatch.setenv("KB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KB_MIN_SCORE", "0")
    monkeypatch.setenv("KB_PROMPT_BUDGET", "1200")

    store = ChromaStore(
        tmp_path / "chroma",
        "documents",
        embed_model="fake",
        dimension=3,
    )
    store.add(
        ids=["a"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["不相关"],
        metadatas=[
            {"file": "a.md", "path": "a.md", "chunk": 0, "page": 0, "file_hash": "1"}
        ],
    )

    service = KnowledgeBaseService(embedder=FakeEmbedder(), store=store)
    service._backend = NotFoundBackend()
    answer, used = service.ask("问题")

    # 分级清理：混合答案保留正文，仅去掉出处尾部
    assert answer.startswith("根据提供的资料")
    assert "保研" in answer
    assert "出处" not in answer
    assert used == []


def test_pure_refusal_is_normalized(tmp_path, monkeypatch):
    monkeypatch.setenv("KB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KB_MIN_SCORE", "0")

    store = ChromaStore(
        tmp_path / "chroma",
        "documents",
        embed_model="fake",
        dimension=3,
    )
    store.add(
        ids=["a"],
        embeddings=[[1.0, 0.0, 0.0]],
        documents=["不相关"],
        metadatas=[
            {"file": "a.md", "path": "a.md", "chunk": 0, "page": 0, "file_hash": "1"}
        ],
    )

    class NoAnswerBackend:
        def chat(self, messages, stream=False):
            return "资料未提及。出处：【无】"

    service = KnowledgeBaseService(embedder=FakeEmbedder(), store=store)
    service._backend = NoAnswerBackend()
    answer, used = service.ask("问题")

    assert answer == "资料未提及。"
    assert used == []


def test_budget_subtracts_configurable_output_tokens(tmp_path, monkeypatch):
    monkeypatch.setenv("KB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KB_MIN_SCORE", "0")
    monkeypatch.setenv("KB_NUM_CTX", "2048")
    monkeypatch.setenv("KB_MAX_OUTPUT_TOKENS", "1024")

    store = ChromaStore(
        tmp_path / "chroma",
        "documents",
        embed_model="fake",
        dimension=3,
    )
    store.add(
        ids=[f"c{index}" for index in range(5)],
        embeddings=[[1.0, 0.0, 0.0] for _ in range(5)],
        documents=["内" * 500 for _ in range(5)],
        metadatas=[
            {
                "file": f"c{index}.md",
                "path": f"c{index}.md",
                "chunk": 0,
                "page": 0,
                "file_hash": str(index),
            }
            for index in range(5)
        ],
    )

    service = KnowledgeBaseService(embedder=FakeEmbedder(), store=store)
    service._backend = FakeBackend()
    answer, used = service.ask("问题")

    # budget = max(512, 2048 - 1024) = 1024；固定开销约 127，上下文预算约 897，
    # 每个片段 500 + 48 = 548，只够 1 个。旧实现按 num_ctx-512=1536 会保留 2 个。
    assert answer == "答案"
    assert len(used) == 1


def test_prompt_budget_equals_num_ctx_minus_output_limit(monkeypatch, tmp_path):
    from app.api import service as service_module

    monkeypatch.setenv("KB_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("KB_NUM_CTX", "4096")
    monkeypatch.setenv("KB_MAX_OUTPUT_TOKENS", "2048")
    monkeypatch.setenv("KB_PROMPT_BUDGET", "0")

    captured = {}

    def fake_generate(backend, question, chunks, **kwargs):
        captured["budget"] = kwargs["prompt_budget_chars"]
        return "答案", []

    monkeypatch.setattr(service_module, "generate_answer", fake_generate)

    store = ChromaStore(
        tmp_path / "chroma",
        "documents",
        embed_model="fake",
        dimension=3,
    )
    service = KnowledgeBaseService(embedder=FakeEmbedder(), store=store)
    service._backend = FakeBackend()
    service.ask("问题")

    assert captured["budget"] == 4096 - 2048
