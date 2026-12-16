import re
from pathlib import Path

from langchain_core.documents import Document


class UnsupportedFormatError(ValueError):
    pass


class EmptyDocumentError(ValueError):
    pass


def normalize_text(text: str) -> str:
    text = text.replace("\u3000", " ").replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    lines = [line for line in lines if line]
    return "\n".join(lines)


def read_pdf(path: Path) -> list[Document]:
    from langchain_community.document_loaders import PyPDFLoader

    loader = PyPDFLoader(str(path))
    return loader.load()


def read_docx(path: Path) -> list[Document]:
    from docx import Document as DocxDocument

    doc = DocxDocument(str(path))
    parts = [p.text for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    if not parts:
        return []
    return [Document(page_content="\n".join(parts), metadata={"source": str(path)})]


def read_text_file(path: Path) -> list[Document]:
    raw = path.read_bytes()
    for encoding in ("utf-8", "gb18030"):
        try:
            text = raw.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    else:
        text = raw.decode("utf-8", errors="ignore")
    return [Document(page_content=text, metadata={"source": str(path)})]


READERS = {
    ".pdf": read_pdf,
    ".docx": read_docx,
    ".md": read_text_file,
    ".txt": read_text_file,
}


def load_document(path: str | Path) -> list[Document]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(str(p))
    reader = READERS.get(p.suffix.lower())
    if reader is None:
        raise UnsupportedFormatError(f"不支持的格式: {p.suffix}")
    documents = []
    for doc in reader(p):
        text = normalize_text(doc.page_content)
        if not text:
            continue
        doc.page_content = text
        metadata = dict(doc.metadata or {})
        page_label = metadata.get("page_label")
        if page_label is not None:
            try:
                metadata["page"] = int(page_label)
            except (TypeError, ValueError):
                metadata.pop("page", None)
        else:
            metadata.pop("page", None)
        metadata["source"] = str(p)
        doc.metadata = metadata
        documents.append(doc)
    if not documents:
        raise EmptyDocumentError(f"未提取到文本: {p.name}")
    return documents
