import re

UNSUPPORTED_ANSWER = "资料未提及。"

NOT_FOUND_PATTERN = re.compile(
    r"未提及|未提到|未说明|未规定|未明确|未提供|未找到|"
    r"未直接(?:提及|提到|说明)|未明确(?:提及|提到|说明)|"
    r"没有(?:提及|提到|说明|规定|明确|找到|相关)|"
    r"资料(?:中|里)?没有|"
    r"无法(?:从资料|确定|回答|确认)|"
    r"未在.{0,12}(?:提及|提到|说明|明确)"
)


def location_label(page: int, chunk_index: int) -> str:
    if page > 0:
        return f"第 {page} 页"
    return f"第 {chunk_index + 1} 个片段"


def is_unsupported(text: str) -> bool:
    return bool(NOT_FOUND_PATTERN.search(text))


CITATION_MARK_PATTERN = re.compile(r"出\s*处\s*[:：]")
CITATION_LIKE_PATTERN = re.compile(r"\[\d+\]|【\d+】|【无[^】]*】|\S+\.(?:md|txt|pdf|docx?)")
CITATION_NUMBER_PATTERN = re.compile(r"[\[【](\d+)[\]】]")


def extract_citation_indices(text: str) -> list[int]:
    """解析答案「出处：」后的片段编号（1 起始，按出现顺序去重）。"""
    if not isinstance(text, str):
        return []
    match = CITATION_MARK_PATTERN.search(text)
    if not match:
        return []
    indices: list[int] = []
    for number in CITATION_NUMBER_PATTERN.findall(text[match.end():]):
        index = int(number)
        if index > 0 and index not in indices:
            indices.append(index)
    return indices


def strip_citation_tail(text: str) -> str:
    if not isinstance(text, str):
        return ""
    for match in CITATION_MARK_PATTERN.finditer(text):
        tail = text[match.end():].split("\n", 1)[0].split("出处", 1)[0]
        if CITATION_LIKE_PATTERN.search(tail):
            return text[: match.start()].strip()
    return text.strip()


def clean_unsupported_answer(text: str) -> str:
    """拒答分级清理：纯拒答统一为固定文案，混合答案保留正文、只去出处。"""
    core = strip_citation_tail(text)
    compact = re.sub(r"\s+", "", core)
    if len(compact) <= 20:
        return UNSUPPORTED_ANSWER
    return core
