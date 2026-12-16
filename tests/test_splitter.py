import pytest
from langchain_core.documents import Document

from app.core.splitter import create_splitter, split_documents, split_text


def test_split_keeps_metadata():
    doc = Document(page_content="第一点。第二点！第三点？" * 40, metadata={"source": "a.md"})
    chunks = split_documents([doc], chunk_size=80, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(chunk.metadata["source"] == "a.md" for chunk in chunks)
    assert all(chunk.page_content.strip() for chunk in chunks)


def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        create_splitter(100, 100)


def test_empty_text_returns_empty_list():
    assert split_text("", 100, 10) == []
