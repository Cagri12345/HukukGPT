"""Türk Hukuk kanunları için özelleştirilmiş metin bölücü (Text Splitter) modülü.

Uzun hukuki metinleri ve kanunları, anlam bütünlüğünü kaybetmeden
dil modelinin (LLM) bağlam penceresine (context window) sığacak
yapısal parçalara (chunk) böler.
"""

from typing import List, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from config.settings import settings


class TurkHukukTextSplitter:
    """Türk Hukuk sistemi belgelerini yapısal olarak parçalara ayıran sınıf."""

    def __init__(
            self,
            chunk_size: Optional[int] = None,
            chunk_overlap: Optional[int] = None,
            separators: Optional[List[str]] = None
    ) -> None:
        self.chunk_size = chunk_size or settings.CHUNK_SIZE
        self.chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
        self.separators = separators or settings.TEXT_SEPARATORS

        self.splitter = RecursiveCharacterTextSplitter(
            separators=self.separators,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            is_separator_regex=False
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Doküman listesini parçalara (chunk) böler ve metadataları korur."""
        if not documents:
            return []

        return self.splitter.split_documents(documents)

    def split_text(self, text: str) -> List[str]:
        """Tek bir metin dizgesini (string) parçalara böler."""
        return self.splitter.split_text(text)