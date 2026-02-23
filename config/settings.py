"""Uygulama yapılandırma ayarları.

Pydantic settings kullanarak merkezi yapılandırma yönetimi sağlar.
Ortam değişkenlerini yükler ve yapılandırma değerlerine tip güvenli erişim sunar.
"""

import os
from pathlib import Path
from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv()


class Settings(BaseSettings):
    """Ortam değişkenlerinden yüklenen uygulama ayarları."""

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    OLLAMA_NUM_GPU: int = int(os.getenv("OLLAMA_NUM_GPU", "33"))
    OLLAMA_NUM_THREAD: int = int(os.getenv("OLLAMA_NUM_THREAD", "6"))

    LLM_MODEL_NAME: str = os.getenv("LLM_MODEL_NAME", "qwen3:8b")
    LLM_TEMPERATURE: float = 0.01
    LLM_MAX_NEW_TOKENS: int = 2048
    LLM_TOP_P: float = 0.8
    LLM_TOP_K: int = 20
    LLM_REPETITION_PENALTY: float = 1.3

    EMBEDDING_MODEL: str = "text-embedding-3-small"
    EMBEDDING_DIMENSION: int = 1536

    CHROMA_DB_PATH: str = os.getenv("CHROMA_DB_PATH", "./database/chroma_db")
    RECORD_MANAGER_DB_PATH: str = os.getenv("RECORD_MANAGER_DB_PATH", "./database/record_manager.db")
    CHROMA_COLLECTION_NAME: str = "hukuk_kanunlari"

    DOCUMENTS_PATH: str = os.getenv("DOCUMENTS_PATH", "./documents")
    PROJECT_ROOT: Path = Path(__file__).parent.parent

    # ÖNEMLİ: Hukuk metinleri için MADDE bazlı özel bölme ayraçları
    TEXT_SEPARATORS: list = [
        "\nMADDE", "\nMadde",
        "\nBÖLÜM", "\nBölüm",
        "\nKISIM", "\nKısım",
        "\nFASIL", "\nFasıl",
        "\n\n", "\n", " ", ""
    ]

    # Tek bir maddenin veya başlığın yarıda kesilmemesi için yüksek tutulmuş değerler
    CHUNK_SIZE: int = 1200
    CHUNK_OVERLAP: int = 200

    # Doğru maddenin kaybolma ihtimalini azaltmak için geniş getirme (retrieval) havuzu
    RETRIEVER_K: int = 15

    # Madde numarası içeren sorgularda exact-match (BM25) daha iyi çalıştığı için ağırlığı
    BM25_WEIGHT: float = 0.55
    SEMANTIC_WEIGHT: float = 0.45

    # Fazla chunk gelince context'in kırpılmasını önlemek için geniş limit
    MAX_CONTEXT_LENGTH: int = 6000

    # LLM'i gereksiz sorulardan (hukuk dışı) koruyan filtreleme ayarları
    ENABLE_QUESTION_FILTERING: bool = True
    MIN_LEGAL_KEYWORDS: int = 1

    class Config:
        """Pydantic yapılandırması."""
        env_file = ".env"
        case_sensitive = True


settings = Settings()


def create_directories() -> None:
    """Gerekli proje dizinlerini yoksa oluşturur."""
    directories = [
        settings.CHROMA_DB_PATH,
        settings.DOCUMENTS_PATH,
        os.path.dirname(settings.RECORD_MANAGER_DB_PATH)
    ]

    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)