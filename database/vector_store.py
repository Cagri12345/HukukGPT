"""ChromaDB tabanlı hukuki vektör veritabanı yönetim modülü.

Dokümanların embedding'lerini (vektörlerini) saklar, indeksler ve
tekrar eden kayıtları (duplicate) MD5 hash yöntemiyle engeller.
"""

from typing import List, Dict, Any, Set
import hashlib
import json
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document

from config.settings import settings
from core.embeddings import get_embeddings


class HukukVectorStore:
    """ChromaDB işlemlerini yöneten ana veritabanı sınıfı."""

    def __init__(self) -> None:
        self.embeddings = get_embeddings().get_embeddings()

        self.vector_store = Chroma(
            collection_name=settings.CHROMA_COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=settings.CHROMA_DB_PATH
        )

        self.index_file = Path(settings.CHROMA_DB_PATH) / "indexed_docs.json"
        self.indexed_hashes = self._load_indexed_hashes()

    def _load_indexed_hashes(self) -> Set[str]:
        """Daha önce indekslenmiş dokümanların hash listesini yükler."""
        if self.index_file.exists():
            try:
                with open(self.index_file, 'r', encoding='utf-8') as f:
                    return set(json.load(f))
            except Exception:
                return set()
        return set()

    def _save_indexed_hashes(self) -> None:
        """Yeni eklenen dokümanların hash listesini diske kaydeder."""
        self.index_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.index_file, 'w', encoding='utf-8') as f:
            json.dump(list(self.indexed_hashes), f)

    def _get_doc_hash(self, doc: Document) -> str:
        """İçerik ve kaynağa dayalı benzersiz bir MD5 hash üretir."""
        content = doc.page_content + str(doc.metadata.get('source', ''))
        return hashlib.md5(content.encode('utf-8')).hexdigest()

    def add_documents(self, documents: List[Document], cleanup: str = "incremental") -> Dict[str, int]:
        """Dokümanları akıllı indeksleme ile veritabanına ekler."""
        if not documents:
            return {'num_added': 0, 'num_updated': 0, 'num_skipped': 0, 'num_deleted': 0}

        if cleanup == "full":
            self.clear_collection()
            self.indexed_hashes = set()

        new_docs = []
        skipped = 0

        for doc in documents:
            doc_hash = self._get_doc_hash(doc)
            if doc_hash not in self.indexed_hashes:
                new_docs.append(doc)
                self.indexed_hashes.add(doc_hash)
            else:
                skipped += 1

        added = 0
        if new_docs:
            batch_size = 5000
            for i in range(0, len(new_docs), batch_size):
                batch = new_docs[i: i + batch_size]
                self.vector_store.add_documents(batch)

            added = len(new_docs)
            self._save_indexed_hashes()

        return {
            'num_added': added,
            'num_updated': 0,
            'num_skipped': skipped,
            'num_deleted': 0
        }

    def clear_collection(self) -> None:
        """Koleksiyonu (veritabanını) tamamen temizler."""
        try:
            self.vector_store.delete_collection()
        except Exception:
            pass

        self.vector_store = Chroma(
            collection_name=settings.CHROMA_COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=settings.CHROMA_DB_PATH
        )

    def get_retriever(self, k: int = None):
        """LangChain uyumlu bir retriever objesi döndürür."""
        k = k or settings.RETRIEVER_K
        return self.vector_store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": k}
        )

    def get_collection_stats(self) -> Dict[str, Any]:
        """Veritabanı istatistiklerini döndürür."""
        count = self.vector_store._collection.count()
        return {
            'collection_name': settings.CHROMA_COLLECTION_NAME,
            'total_documents': count,
            'persist_directory': settings.CHROMA_DB_PATH
        }


_vector_store_instance = None


def get_vector_store() -> HukukVectorStore:
    """Global Vector Store instance'ını döndürür (Singleton pattern)."""
    global _vector_store_instance
    if _vector_store_instance is None:
        _vector_store_instance = HukukVectorStore()
    return _vector_store_instance