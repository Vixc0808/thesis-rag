import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    root: Path
    data_dir: Path
    upload_dir: Path
    chroma_dir: Path
    collection: str
    embed_model: str
    embed_device: str
    embed_batch: int
    embed_max_tokens: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_score: float
    max_upload_mb: int
    history_max_turns: int
    history_max_chars: int
    prompt_budget_chars: int
    llm_backend: str
    ollama_base_url: str
    ollama_model: str
    num_ctx: int
    max_output_tokens: int
    cloud_base_url: str
    cloud_model: str
    cloud_api_key: str
    temperature: float


def _resolve_path(name: str, default: Path) -> Path:
    path = Path(os.getenv(name) or str(default))
    return path if path.is_absolute() else ROOT / path


def get_settings() -> Settings:
    data_dir = _resolve_path("KB_DATA_DIR", ROOT / "data")
    return Settings(
        root=ROOT,
        data_dir=data_dir,
        upload_dir=_resolve_path("KB_UPLOAD_DIR", data_dir / "uploads"),
        chroma_dir=_resolve_path("KB_CHROMA_DIR", data_dir / "chroma"),
        collection=os.getenv("KB_COLLECTION", "documents"),
        embed_model=os.getenv("KB_EMBED_MODEL", "BAAI/bge-m3"),
        embed_device=os.getenv("KB_EMBED_DEVICE", "cpu"),
        embed_batch=int(os.getenv("KB_EMBED_BATCH", "16")),
        embed_max_tokens=int(os.getenv("KB_EMBED_MAX_TOKENS", "1024")),
        chunk_size=int(os.getenv("KB_CHUNK_SIZE", "600")),
        chunk_overlap=int(os.getenv("KB_CHUNK_OVERLAP", "100")),
        top_k=int(os.getenv("KB_TOP_K", "5")),
        min_score=float(os.getenv("KB_MIN_SCORE", "0.35")),
        max_upload_mb=int(os.getenv("KB_MAX_UPLOAD_MB", "50")),
        history_max_turns=int(os.getenv("KB_HISTORY_MAX_TURNS", "6")),
        history_max_chars=int(os.getenv("KB_HISTORY_MAX_CHARS", "1200")),
        prompt_budget_chars=int(os.getenv("KB_PROMPT_BUDGET", "0")),
        llm_backend=os.getenv("KB_LLM_BACKEND", "ollama"),
        ollama_base_url=os.getenv("KB_OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
        ollama_model=os.getenv("KB_OLLAMA_MODEL", "qwen2.5:7b"),
        num_ctx=int(os.getenv("KB_NUM_CTX", "4096")),
        max_output_tokens=int(os.getenv("KB_MAX_OUTPUT_TOKENS", "512")),
        cloud_base_url=os.getenv("KB_CLOUD_BASE_URL", "https://api.deepseek.com/v1"),
        cloud_model=os.getenv("KB_CLOUD_MODEL", "deepseek-chat"),
        cloud_api_key=os.getenv("KB_CLOUD_API_KEY", ""),
        temperature=float(os.getenv("KB_TEMPERATURE", "0.0")),
    )
