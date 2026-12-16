import logging
from dataclasses import dataclass, replace

from app.core.formatting import UNSUPPORTED_ANSWER, location_label
from app.core.schema import Retrieved

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "你是私有文档知识库问答助手。只根据提供的资料回答，不得使用资料以外的知识，"
    "也不要推测或根据相邻学年、相近内容推断。"
    "资料不足以回答时，直接回答「资料未提及」，不要给出处，不要补充建议或延伸。"
    "能回答时，回答末尾用「出处：」列出用到的片段编号和文件名。"
)

CHUNK_OVERHEAD = 48


@dataclass
class PromptBundle:
    messages: list[dict]
    chunks: list[Retrieved]


def _clip(text: str, limit: int) -> str:
    if limit > 0 and len(text) > limit:
        if limit == 1:
            return "…"
        return text[: limit - 1] + "…"
    return text


def trim_history(
    history: list[dict] | None,
    max_turns: int = 6,
    max_chars: int = 1200,
) -> list[dict]:
    if not history:
        return []
    items = [
        {"role": item.get("role"), "content": item.get("content")}
        for item in history
        if item.get("role") in {"user", "assistant"} and item.get("content")
    ]
    if max_turns > 0 and len(items) > max_turns * 2:
        logger.info("历史裁剪: 原始 %d 条，保留最近 %d 轮", len(items), max_turns)
        items = items[-max_turns * 2 :]
    kept: list[dict] = []
    used = 0
    for item in reversed(items):
        remaining = max_chars - used
        if remaining <= 0:
            break
        content = _clip(str(item["content"]), remaining)
        kept.append({"role": item["role"], "content": content})
        used += len(content)
    kept.reverse()
    if len(kept) < len(items):
        logger.info("历史裁剪: 按字符预算保留 %d/%d 条", len(kept), len(items))
    return kept


def fit_chunks(chunks: list[Retrieved], budget_chars: int | None) -> list[Retrieved]:
    if budget_chars is None:
        return chunks
    kept: list[Retrieved] = []
    used = 0
    for chunk in chunks:
        cost = len(chunk.text) + CHUNK_OVERHEAD
        if used + cost <= budget_chars:
            kept.append(chunk)
            used += cost
            continue
        if not kept:
            allow = budget_chars - CHUNK_OVERHEAD
            if allow > 0:
                kept.append(replace(chunk, text=chunk.text[:allow] + "…"))
        break
    if len(kept) < len(chunks):
        logger.info("预算裁剪: 保留 %d/%d 片段", len(kept), len(chunks))
    return kept


def format_context(chunks: list[Retrieved]) -> str:
    blocks = []
    for index, chunk in enumerate(chunks, 1):
        location = location_label(chunk.page, chunk.chunk_index)
        blocks.append(f"[{index}] {chunk.source} {location}\n{chunk.text}")
    return "\n\n".join(blocks)


def prepare_prompt(
    question: str,
    chunks: list[Retrieved],
    history: list[dict] | None = None,
    max_history_turns: int = 6,
    max_history_chars: int = 1200,
    prompt_budget_chars: int = 0,
) -> PromptBundle:
    history_items = trim_history(history, max_history_turns, max_history_chars)

    if prompt_budget_chars > 0:
        fixed = len(SYSTEM_PROMPT) + len(question) + 32
        history_chars = sum(len(item["content"]) for item in history_items)
        context_budget: int | None = max(0, prompt_budget_chars - fixed - history_chars)
    else:
        context_budget = None
    kept_chunks = fit_chunks(chunks, context_budget)

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.extend(history_items)
    if kept_chunks:
        context = format_context(kept_chunks)
    else:
        context = "（未检索到相关资料）"
    messages.append(
        {
            "role": "user",
            "content": f"资料:\n{context}\n\n问题: {question}",
        }
    )
    return PromptBundle(messages=messages, chunks=kept_chunks)


def build_messages(
    question: str,
    chunks: list[Retrieved],
    history: list[dict] | None = None,
    max_history_turns: int = 6,
    max_history_chars: int = 1200,
    prompt_budget_chars: int = 0,
) -> list[dict]:
    return prepare_prompt(
        question,
        chunks,
        history,
        max_history_turns=max_history_turns,
        max_history_chars=max_history_chars,
        prompt_budget_chars=prompt_budget_chars,
    ).messages


def generate_answer(
    backend,
    question: str,
    chunks: list[Retrieved],
    history: list[dict] | None = None,
    stream: bool = False,
    max_history_turns: int = 6,
    max_history_chars: int = 1200,
    prompt_budget_chars: int = 0,
    return_chunks: bool = False,
):
    bundle = prepare_prompt(
        question,
        chunks,
        history,
        max_history_turns=max_history_turns,
        max_history_chars=max_history_chars,
        prompt_budget_chars=prompt_budget_chars,
    )
    if not bundle.chunks:
        result: object = UNSUPPORTED_ANSWER
        if stream:
            result = iter([UNSUPPORTED_ANSWER])
    else:
        result = backend.chat(bundle.messages, stream=stream)
    if return_chunks:
        return result, bundle.chunks
    return result
