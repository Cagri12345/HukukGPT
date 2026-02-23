"""Dökümanların vektör temsiline dönüştürülmesi için metin embedding modülü.

OpenAI'nin text-embedding-3-small modelini kullanarak hukuki dökümanları
semantik arama (semantic search) için vektör temsillerine çevirir.
"""

from typing import List
from langchain_openai import OpenAIEmbeddings
from config.settings import settings


class HukukEmbeddings:
    """Hukuki dokümanlar için optimize edilmiş embedding arayüzü."""

    def __init__(self) -> None:
        if not settings.OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY bulunamadı! .env dosyasını kontrol edin."
            )

        self.embeddings = OpenAIEmbeddings(
            model=settings.EMBEDDING_MODEL,
            openai_api_key=settings.OPENAI_API_KEY,
            chunk_size=1000,
            max_retries=3
        )

    def get_embeddings(self) -> OpenAIEmbeddings:
        """LangChain uyumlu OpenAIEmbeddings objesini döndürür."""
        return self.embeddings

    def embed_query(self, text: str) -> List[float]:
        """Tek bir metin sorgusunu vektöre dönüştürür."""
        return self.embeddings.embed_query(text)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Birden fazla dokümanı toplu olarak vektöre dönüştürür."""
        return self.embeddings.embed_documents(texts)


_embeddings_instance = None


def get_embeddings() -> HukukEmbeddings:
    """Global embedding instance'ını döndürür (Singleton pattern)."""
    global _embeddings_instance
    if _embeddings_instance is None:
        _embeddings_instance = HukukEmbeddings()
    return _embeddings_instance