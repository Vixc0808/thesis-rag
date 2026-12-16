from dataclasses import dataclass, field


@dataclass
class Chunk:
    id: str
    text: str
    source: str
    path: str
    chunk_index: int
    page: int
    file_hash: str


@dataclass
class Retrieved:
    text: str
    source: str
    path: str
    chunk_index: int
    page: int
    distance: float
    score: float


@dataclass
class IngestResult:
    source: str
    chunks: int
    skipped: bool = False
    reason: str = ""
    skipped_details: list[dict] = field(default_factory=list)
