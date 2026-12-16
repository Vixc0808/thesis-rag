from app.core.chain import (
    build_messages,
    format_context,
    generate_answer,
    prepare_prompt,
)
from app.core.schema import Retrieved


def make_hit(page: int, chunk_index: int = 0) -> Retrieved:
    return Retrieved(
        text="内容",
        source="a.pdf",
        path="a.pdf",
        chunk_index=chunk_index,
        page=page,
        distance=0.1,
        score=0.9,
    )


def test_pdf_page_is_one_based():
    context = format_context([make_hit(1)])
    assert "第 1 页" in context
    assert "第 1 个片段" not in context


def test_system_prompt_forbids_citation_when_unsupported():
    from app.core.chain import SYSTEM_PROMPT

    assert "不要给出处" in SYSTEM_PROMPT


def test_non_pdf_uses_chunk_index_plus_one():
    context = format_context([make_hit(0, chunk_index=2)])
    assert "第 3 个片段" in context
    assert "第 0 个片段" not in context


class ExplodingBackend:
    def chat(self, messages, stream=False):
        raise AssertionError("空检索结果不应调用大模型")


def test_empty_chunks_returns_not_mentioned_without_llm():
    assert generate_answer(ExplodingBackend(), "问题", []) == "资料未提及。"


def test_empty_chunks_stream_returns_not_mentioned_without_llm():
    chunks = list(generate_answer(ExplodingBackend(), "问题", [], stream=True))
    assert chunks == ["资料未提及。"]


def make_long_hit(text_len: int, chunk_index: int = 0) -> Retrieved:
    return Retrieved(
        text="内" * text_len,
        source="a.pdf",
        path="a.pdf",
        chunk_index=chunk_index,
        page=1,
        distance=0.1,
        score=0.9,
    )


def test_history_trimmed_by_turns_and_chars():
    history = [
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"第{index}条" + "内" * 300,
        }
        for index in range(20)
    ]
    messages = build_messages(
        "问题",
        [make_hit(1)],
        history=history,
        max_history_turns=2,
        max_history_chars=700,
        prompt_budget_chars=0,
    )
    kept_history = messages[1:-1]
    assert len(kept_history) <= 4
    assert sum(len(item["content"]) for item in kept_history) <= 700
    assert kept_history[-1]["content"].startswith("第19条")
    assert all(not item["content"].startswith("第0条") for item in kept_history)


def test_context_fit_to_prompt_budget():
    chunks = [make_long_hit(1000, index) for index in range(5)]
    messages = build_messages("问题", chunks, prompt_budget_chars=1200)
    content = messages[-1]["content"]
    assert "[1]" in content
    assert "[2]" not in content
    assert len(content) <= 1200


def test_zero_budget_keeps_all_chunks():
    chunks = [make_long_hit(200, index) for index in range(5)]
    messages = build_messages("问题", chunks, prompt_budget_chars=0)
    assert "[5]" in messages[-1]["content"]


class EchoBackend:
    def chat(self, messages, stream=False):
        return "答"


def test_prepare_prompt_returns_used_chunks():
    chunks = [make_long_hit(1000, index) for index in range(5)]
    bundle = prepare_prompt("问题", chunks, prompt_budget_chars=1200)
    assert len(bundle.chunks) == 1
    assert "[1]" in bundle.messages[-1]["content"]
    assert "[2]" not in bundle.messages[-1]["content"]


def test_generate_answer_returns_used_chunks():
    chunks = [make_long_hit(1000, index) for index in range(5)]
    answer, used = generate_answer(
        EchoBackend(),
        "问题",
        chunks,
        prompt_budget_chars=1200,
        return_chunks=True,
    )
    assert answer == "答"
    assert len(used) == 1


def test_budget_empty_does_not_call_llm():
    answer, used = generate_answer(
        ExplodingBackend(),
        "问题",
        [make_hit(1)],
        prompt_budget_chars=1,
        return_chunks=True,
    )
    assert answer == "资料未提及。"
    assert used == []
