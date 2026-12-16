import pytest
from docx import Document as DocxDocument

from app.core.loaders import EmptyDocumentError, UnsupportedFormatError, load_document


def test_markdown(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("# 标题\n正文内容", encoding="utf-8")
    docs = load_document(path)
    assert len(docs) == 1
    assert "正文内容" in docs[0].page_content
    assert docs[0].metadata["source"] == str(path)


def test_docx_paragraphs_and_tables(tmp_path):
    path = tmp_path / "a.docx"
    doc = DocxDocument()
    doc.add_paragraph("第一段")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "甲"
    table.cell(0, 1).text = "乙"
    doc.save(path)

    docs = load_document(path)
    text = docs[0].page_content
    assert "第一段" in text
    assert "甲 | 乙" in text


def test_unsupported_format(tmp_path):
    path = tmp_path / "a.xyz"
    path.write_text("x", encoding="utf-8")
    with pytest.raises(UnsupportedFormatError):
        load_document(path)


def test_empty_document(tmp_path):
    path = tmp_path / "empty.md"
    path.write_text("   \n\n", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        load_document(path)


def test_pdf_page_label_is_one_based(tmp_path, monkeypatch):
    from langchain_core.documents import Document

    from app.core import loaders

    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.4")
    monkeypatch.setitem(
        loaders.READERS,
        ".pdf",
        lambda p: [
            Document(
                page_content="首页内容",
                metadata={"source": str(p), "page": 0, "page_label": "1"},
            )
        ],
    )
    docs = load_document(path)
    assert docs[0].metadata["page"] == 1
