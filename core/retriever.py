"""BM25 ve semantik aramayı birleştiren hibrit doküman retriever modülü.

Kullanıcı sorgularını analiz eder, hukuki bağlamı genişletir ve
ChromaDB üzerinden en alakalı kanun maddelerini dinamik ağırlıklandırma ile getirir.
"""

from typing import List, Dict, Any, Optional
import re

from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from config.settings import settings


class SimpleEnsembleRetriever:
    """Ağırlıklı puanlama ile birden fazla retriever'ı birleştiren ensemble aracı."""

    def __init__(self, retrievers: List[Any], weights: List[float]) -> None:
        self.retrievers = retrievers
        self.weights = weights

    def get_relevant_documents(self, query: str) -> List[Document]:
        all_docs = []
        for retriever, weight in zip(self.retrievers, self.weights):
            docs = retriever.invoke(query)
            for i, doc in enumerate(docs):
                score = weight * (len(docs) - i) / len(docs) if docs else 0
                all_docs.append((doc, score))

        doc_scores: Dict[str, float] = {}
        doc_map: Dict[str, Document] = {}

        for doc, score in all_docs:
            doc_id = doc.page_content[:100]
            if doc_id in doc_scores:
                doc_scores[doc_id] += score
            else:
                doc_scores[doc_id] = score
                doc_map[doc_id] = doc

        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_map[doc_id] for doc_id, _ in sorted_docs]


class HukukRetriever:
    """Türkçe hukuki dokümanlar için optimize edilmiş hibrit retriever."""

    def __init__(self) -> None:
        from database.vector_store import get_vector_store

        self.vector_store = get_vector_store()
        self.ensemble_retriever = None
        self._documents_cache = []

        self.legal_keywords = [
            'kanun', 'madde', 'hukuk', 'mevzuat', 'yasa', 'sayılı', 'fıkra', 'bent', 'paragraf',
            'yönetmelik', 'tüzük', 'mahkeme', 'dava', 'ceza', 'tazminat', 'savcı', 'hakim',
            'avukat', 'sanık', 'mağdur', 'tanık', 'delil', 'karar', 'temyiz', 'istinaf',
            'icra', 'infaz', 'tebliğ', 'işçi', 'işveren', 'kıdem', 'ihbar', 'fesih',
            'izin', 'mesai', 'ücret', 'maaş', 'prim', 'istifa', 'iş kazası', 'sgk',
            'emeklilik', 'sigorta', 'kiracı', 'kiraya veren', 'ev sahibi', 'kira',
            'taşınmaz', 'emlak', 'kat mülkiyeti', 'tapu', 'ipotek', 'miras', 'velayet',
            'nafaka', 'boşanma', 'evlilik', 'nişan', 'nişanlı', 'aile', 'eş', 'ayrılık',
            'vasiyetname', 'vasiyet', 'mirasbırakan', 'anonim şirket', 'limited şirket',
            'yönetim kurulu', 'genel kurul', 'hissedar', 'pay sahibi', 'şirket',
            'ticaret sicil', 'sermaye', 'hakaret', 'iftira', 'tehdit', 'şantaj',
            'dolandırıcılık', 'hırsızlık', 'darp', 'yaralama', 'şiddet', 'taciz', 'gasp',
            'sahtecilik', 'zimmet', 'rüşvet', 'trafik', 'kaza', 'ehliyet', 'araç', 'yaya',
            'borç', 'alacak', 'sözleşme', 'taahhüt', 'ödeme', 'tüketici', 'garanti',
            'cayma', 'iade', 'satış', 'mesafeli', 'internet alışveriş', 'e-ticaret',
            'depozito', 'hak', 'görev', 'yükümlülük', 'yasak', 'suç', 'kabahat',
            'para cezası', 'hapis', 'tutuklama', 'gözaltı', 'şikayet', 'başvuru',
        ]

        self.non_legal_keywords = [
            'ofsayt', 'gol', 'korner', 'faul', 'basketbol', 'voleybol', 'tenis',
            'şampiyon', 'kaleci', 'forvet', 'yemek tarifi', 'nasıl pişirilir', 'tarif',
            'pilav nasıl', 'çorba nasıl', 'netflix dizi', 'film öner', 'oyun öner',
            'hava durumu', 'günaydın', 'iyi geceler', 'naber', 'ne haber',
        ]

        self._query_expansions = {
            'vasiyetname': 'vasiyetname vasiyet yapma yaş şartı TMK Türk Medeni Kanunu',
            'vasiyet': 'vasiyetname vasiyet yapma yaş şartı TMK Türk Medeni Kanunu',
            'anonim şirket': 'anonim şirket yönetim kurulu üye sayısı TTK Türk Ticaret Kanunu',
            'yönetim kurulu': 'yönetim kurulu anonim şirket üye sayısı TTK',
            'mesafeli satış': 'mesafeli sözleşme cayma hakkı 14 gün TKHK internet alışveriş iade',
            'internet iade': 'mesafeli sözleşme cayma hakkı 14 gün TKHK internet alışveriş iade',
            'indirimli iade': 'mesafeli sözleşme cayma hakkı TKHK iade hakkı',
            'cayma hakkı': 'mesafeli sözleşme cayma hakkı 14 gün TKHK',
            'tahliye': 'tahliye kira TBK ihtiyaç sebebiyle tahliye kiraya veren',
            'ev sahibi çıkarsın': 'tahliye kira TBK ihtiyaç sebebiyle tahliye kiraya veren',
            'depozito': 'güvence bedeli depozito kira TBK üç aylık',
        }

    def _expand_query(self, query: str) -> str:
        """Kısa veya belirsiz sorgulara ilgili kanun terimlerini ekler."""
        query_lower = query.lower()
        expansions_to_add = [exp for kw, exp in self._query_expansions.items() if kw in query_lower]

        if expansions_to_add:
            return query + " " + " ".join(expansions_to_add)
        return query

    def _get_dynamic_weights(self, query: str) -> tuple:
        """Sorgu içeriğine göre BM25 ve semantik arama ağırlıklarını dinamik olarak ayarlar."""
        has_article_number = bool(re.search(r'(madde\s*\d+|\d+\s*\.?\s*madde|m\.\s*\d+)', query.lower()))
        has_law_number = bool(re.search(r'\d{4}\s*sayılı|\b\d{4}\b', query.lower()))

        if has_article_number or has_law_number:
            return 0.6, 0.4
        return settings.BM25_WEIGHT, settings.SEMANTIC_WEIGHT

    def _is_memory_question(self, query: str) -> bool:
        """Sorunun önceki sohbete atıf (hafıza) sorusu olup olmadığını tespit eder."""
        query_lower = query.lower().strip()
        memory_patterns = [
            'adım', 'adim', 'ismim', 'ismin', 'ismini', 'adını', 'adini', 'adım ne',
            'ismim ne', 'adın ne', 'ne söylemiştim', 'ne soyledim', 'ne demistim',
            'ne demiştim', 'az önce', 'az once', 'daha önce', 'daha once', 'hatırlıyor musun',
            'hatirlıyor musun', 'hatırladın mı', 'söylemiştim', 'soylemiştim', 'demiştim',
            'demistim', 'kaç yıl', 'kac yil', 'kaç yıldır', 'ne zaman söyledim', 'hangi konuda',
            'kaç konu', 'kaç soru', 'neler sordum', 'nasıl çalışıyorum', 'nasil calisiyorum',
        ]

        if any(pattern in query_lower for pattern in memory_patterns):
            return True

        if len(query_lower.replace('?', '').strip()) < 15:
            identity_words = {'adım', 'ismim', 'adim', 'isim', 'ben', 'kim', 'benim'}
            if any(w in identity_words for w in query_lower.split()):
                return True

        return False

    def _is_legal_question(self, query: str) -> bool:
        """Sorgunun hukukla veya sistemin hafızasıyla ilgili olup olmadığını belirler."""
        if not settings.ENABLE_QUESTION_FILTERING or self._is_memory_question(query):
            return True

        query_lower = query.lower()
        if any(kw in query_lower for kw in self.non_legal_keywords):
            return False

        legal_word_count = sum(1 for kw in self.legal_keywords if kw in query_lower)
        return legal_word_count >= settings.MIN_LEGAL_KEYWORDS

    def initialize_retrievers(self, documents: Optional[List[Document]] = None) -> bool:
        """BM25 ve semantik retriever'ları başlatır."""
        semantic_retriever = self.vector_store.get_retriever(k=settings.RETRIEVER_K)

        if documents is None:
            all_docs = self.vector_store.vector_store.get()
            documents = []
            if all_docs and all_docs.get('documents'):
                for i, doc_text in enumerate(all_docs['documents']):
                    if doc_text:
                        metadata = all_docs['metadatas'][i] if all_docs.get('metadatas') else {}
                        documents.append(Document(page_content=doc_text, metadata=metadata or {}))

        self._documents_cache = documents
        if not documents:
            return False

        self._bm25_retriever = BM25Retriever.from_documents(documents=documents, k=settings.RETRIEVER_K)
        self._semantic_retriever = semantic_retriever

        self.ensemble_retriever = SimpleEnsembleRetriever(
            retrievers=[self._bm25_retriever, self._semantic_retriever],
            weights=[settings.BM25_WEIGHT, settings.SEMANTIC_WEIGHT],
        )
        return True

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        """Sorguyu işler, dinamik ağırlıklarla hibrit arama yapar ve deduplike edilmiş sonuçları döndürür."""
        if not self._is_legal_question(query) or self._is_memory_question(query):
            return []

        if self.ensemble_retriever is None and not self.initialize_retrievers():
            return []

        expanded_query = self._expand_query(query)
        bm25_w, sem_w = self._get_dynamic_weights(query)

        dynamic_ensemble = SimpleEnsembleRetriever(
            retrievers=[self._bm25_retriever, self._semantic_retriever],
            weights=[bm25_w, sem_w]
        )

        results = dynamic_ensemble.get_relevant_documents(expanded_query)

        seen = set()
        unique_results = []
        for doc in results:
            fingerprint = doc.page_content[:150].strip()
            if fingerprint not in seen:
                seen.add(fingerprint)
                unique_results.append(doc)

        return unique_results[:(k or settings.RETRIEVER_K)]

    def format_results_for_context(self, documents: List[Document]) -> str:
        """Alınan dokümanları LLM bağlam penceresi (context window) limitlerine göre biçimlendirir."""
        if not documents:
            return "İlgili hukuki bilgi bulunamadı. Genel bilginle cevap verebilirsin."

        context_parts = []
        total_chars = 0

        for i, doc in enumerate(documents, 1):
            file_name = doc.metadata.get('file_name', 'Bilinmeyen')
            kanun_adi = doc.metadata.get('kanun_adi', file_name)
            kanun_no = doc.metadata.get('kanun_no', '')

            header = f"[KANUN: {kanun_adi}]" + (f" (Madde Kaynağı: {kanun_no} Sayılı Kanun)" if kanun_no else "")
            chunk_text = f"{header}\n{doc.page_content}\n"

            if total_chars + len(chunk_text) > settings.MAX_CONTEXT_LENGTH:
                remaining = settings.MAX_CONTEXT_LENGTH - total_chars
                if remaining > 200:
                    context_parts.append(chunk_text[:remaining] + "\n[...kırpıldı]")
                break

            context_parts.append(chunk_text)
            total_chars += len(chunk_text)

        return "\n---\n".join(context_parts)


_retriever_instance = None


def get_retriever() -> HukukRetriever:
    """Global retriever instance'ını döndürür (Singleton pattern)."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = HukukRetriever()
    return _retriever_instance