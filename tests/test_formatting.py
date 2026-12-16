import json
import re
from pathlib import Path

import pytest

from app.core.formatting import (
    clean_unsupported_answer,
    extract_citation_indices,
    is_unsupported,
    strip_citation_tail,
)

RAW_DIR = Path(__file__).resolve().parents[1] / "docs" / "experiments" / "raw"
LEGACY_TAIL_PATTERN = re.compile(r"\n?\s*出\s*处\s*[:：]")


def test_unsupported_variants():
    assert is_unsupported("资料未提及。")
    assert is_unsupported("资料中没有提到该项内容")
    assert is_unsupported("无法从资料确定")
    assert is_unsupported("本制度未规定调休安排")
    assert is_unsupported("无法确认")
    assert is_unsupported("资料中未直接提及该学年信息")
    assert is_unsupported("没有明确提到保研条件")
    assert is_unsupported("未找到相关内容")
    assert is_unsupported("无法回答该问题")
    assert is_unsupported("资料中没有相关信息")
    assert not is_unsupported("迟到超过15分钟记旷工半天。")


def test_strip_citation_tail():
    text = "资料未提及。\n\n出处：[1] a.md 第 1 段"
    assert strip_citation_tail(text) == "资料未提及。"
    assert strip_citation_tail("资料未提及。出处：【无】") == "资料未提及。"
    assert strip_citation_tail("资料未提及。出处：【无相关资料】") == "资料未提及。"


def test_strip_citation_tail_ignores_inline_reference():
    text = "答案前半 出处：见附录，其余按原文执行。"
    assert strip_citation_tail(text) == text


def test_strip_citation_tail_keeps_inline_mention():
    text = "根据第三条，出处：见附件。\n\n出处：[1] a.md 第 1 段"
    assert strip_citation_tail(text) == "根据第三条，出处：见附件。"


def _legacy_strip(text: str) -> str:
    """A4 之前的实现，仅作回归基准，不进生产代码。"""
    return LEGACY_TAIL_PATTERN.split(text, maxsplit=1)[0].strip()


def _load_eval_answers():
    for path in sorted(RAW_DIR.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)["answer"]


def test_strip_citation_tail_matches_legacy_on_eval_data():
    answers = [a for a in _load_eval_answers() if "出处" in a]
    # 锁定样本量：评测数据被改动时本测试会失败并要求重新核对，这是设计意图
    assert len(answers) == 351
    for answer in answers:
        assert strip_citation_tail(answer) == _legacy_strip(answer), answer[:80]


@pytest.mark.parametrize(
    "text,expected",
    [
        # 真实形态：出处在行中（本次回归的根因）
        ("资料未提及。出处：[1] 考勤制度.md 第1段", "资料未提及。"),
        # 全角编号
        ("正文。出处：【1】 客户服务规范.md 第1段，工单时限部分。", "正文。"),
        # 无编号裸文件名
        ("正文。出处：报销制度.md 第1段，报销制度.md 第2段", "正文。"),
        # "资料[1]" 前缀形态
        ("正文。出处：资料[1]，设备清单.md 第1段", "正文。"),
        # 两行出处块：必须整块截掉
        ("正文。\n出处：[1] 培训制度.md 第 1 段\n出处：[1] 培训制度.md 第 3 段", "正文。"),
        # 同一行既有正文提及又有引用尾部：保留提及
        ("根据第三条，出处：见附件。出处：[1] a.md 第1段", "根据第三条，出处：见附件。"),
        # #14 保护：尾部不是引用列表，不截断
        ("答案前半段。出处：见附件一，其余按原文执行。", "答案前半段。出处：见附件一，其余按原文执行。"),
        ("答案。出处分两种情形，需另行说明。", "答案。出处分两种情形，需另行说明。"),
        # 无出处
        ("没有出处的普通回答。", "没有出处的普通回答。"),
        ("资料未提及。", "资料未提及。"),
    ],
)
def test_strip_citation_tail_cases(text, expected):
    assert strip_citation_tail(text) == expected


def test_strip_citation_tail_non_string():
    assert strip_citation_tail(None) == ""
    assert strip_citation_tail(123) == ""


def test_clean_unsupported_answer_grades_by_substance():
    # 纯拒答（含非引用形态的出处）统一为固定文案
    assert clean_unsupported_answer("资料未提及。出处：见附件") == "资料未提及。"
    assert clean_unsupported_answer("资料未提及。出处：【无】") == "资料未提及。"
    # 混合答案保留正文，只去掉出处尾部
    mixed = "工龄4年年假资料未提及。一线城市住宿标准每晚600元。出处：[1] a.md 第1段"
    assert clean_unsupported_answer(mixed) == "工龄4年年假资料未提及。一线城市住宿标准每晚600元。"


def test_extract_citation_indices():
    assert extract_citation_indices("正文。出处：[1] a.md 第1个片段") == [1]
    assert extract_citation_indices("正文。出处：【2】 b.md 第2个片段，[1] a.md") == [2, 1]
    assert extract_citation_indices("正文。出处：[1] a.md，[1] b.md") == [1]
    assert extract_citation_indices("正文没有标注引用") == []
    assert extract_citation_indices("出处：见附件") == []
    assert extract_citation_indices(None) == []


def test_location_label_uses_chunk_wording():
    from app.core.formatting import location_label

    assert location_label(0, 2) == "第 3 个片段"
    assert location_label(4, 2) == "第 4 页"
