"""HukukGPT ana RAG zinciri (Chain) implementasyonu.

Dil modeli (LLM), bilgi getirme (Retrieval), hafıza (Memory) ve prompt
bileşenlerini birleştirerek uçtan uca hukuki soru-cevap hattını yönetir.
"""

import sys
import re
import time
from pathlib import Path
from typing import List, Dict, Any, Iterator

current_file = Path(__file__).resolve()
project_root = current_file.parent

if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage

from core import get_llm, get_retriever, get_memory
from prompts import get_prompts
from config.settings import settings
from utils.logger import get_logger

_logger = get_logger(__name__)


class HukukGPTChain:
    """Türkçe hukuki soru cevaplama için yapılandırılmış ana RAG zinciri."""

    def __init__(self) -> None:
        _logger.info("HukukGPT ana zinciri başlatılıyor...")
        self.llm = get_llm()
        self.retriever = get_retriever()
        self.memory = get_memory()
        self.prompts = get_prompts()

        self.chain = self._create_chain()
        _logger.info("HukukGPT zinciri hazır.")

    def _format_chat_history(self, messages: List[BaseMessage]) -> str:
        """Sohbet geçmişini (son 4 mesaj) prompt bağlamı için biçimlendirir."""
        if not messages:
            return "Henüz sohbet yok."

        formatted = []
        for msg in messages[-4:]:
            if isinstance(msg, HumanMessage):
                formatted.append(f"Kullanıcı: {msg.content}")
            elif isinstance(msg, AIMessage):
                # Context window'u korumak için eski AI cevaplarını kırpıyoruz
                content = msg.content[:200] if len(msg.content) > 200 else msg.content
                formatted.append(f"HukukGPT: {content}")

        return "\n".join(formatted)

    def _create_chain(self):
        """Retrieval ve hafızalı RAG zincirini (LCEL) inşa eder."""
        self.retriever.initialize_retrievers()

        def format_docs(docs) -> str:
            if not docs:
                return "Veritabanında ilgili bilgi bulunamadı. Genel hukuk bilginle cevap verebilirsin."
            return self.retriever.format_results_for_context(docs)

        def safe_retrieve(x: Dict[str, Any]) -> str:
            """Hata yönetimli doküman arama aracı."""
            try:
                docs = self.retriever.retrieve(x["question"])
                return format_docs(docs)
            except Exception as e:
                _logger.warning("Retrieval hatası: %s", e)
                return "Veritabanı aramasında sorun oluştu. Genel bilginle cevap ver."

        # RAG Zinciri (LCEL Sözdizimi)
        rag_chain = (
                {
                    "context": safe_retrieve,
                    "question": lambda x: x["question"],
                    "chat_history": lambda x: self._format_chat_history(x.get("chat_history", []))
                }
                | self.prompts.get_main_prompt()
                | self.llm.get_llm()
                | StrOutputParser()
        )

        return self.memory.create_runnable_with_history(rag_chain)

    def ask(self, question: str, session_id: str = "default", req_id: str = "") -> str:
        """Hukuki soruyu işler ve tek seferde tam metin yanıt döndürür."""
        tag = f"[{req_id}] " if req_id else ""
        try:
            _logger.debug("%sLLM zinciri çağrılıyor | session=%s", tag, session_id)
            llm_start = time.time()

            response = self.chain.invoke(
                {"question": question},
                config={"configurable": {"session_id": session_id}}
            )

            llm_duration = time.time() - llm_start
            cleaned = self._clean_response(response)

            _logger.info(
                "%sLLM tamamlandı | süre=%.2fs | chars=%d | session=%s",
                tag, llm_duration, len(cleaned), session_id
            )
            return cleaned

        except Exception as e:
            _logger.error(
                "%sLLM HATA | %s: %s | session=%s",
                tag, type(e).__name__, str(e), session_id, exc_info=True
            )
            return f"Üzgünüm, bir hata oluştu: {str(e)}\n\nLütfen tekrar deneyin."

    def ask_stream(self, question: str, session_id: str = "default", req_id: str = "") -> Iterator[str]:
        """Soruyu işler ve yanıtı kelime kelime akıtır (stream)."""
        tag = f"[{req_id}] " if req_id else ""
        try:
            _logger.debug("%sStream LLM zinciri çağrılıyor | session=%s", tag, session_id)
            llm_start = time.time()

            # Qwen modeli stream olarak değil tam paket dönüyorsa, yield ile yapay bir stream efekti yaratıyoruz
            response = self.chain.invoke(
                {"question": question},
                config={"configurable": {"session_id": session_id}}
            )

            llm_duration = time.time() - llm_start
            response = self._clean_response(response)

            _logger.info(
                "%sStream LLM tamamlandı | süre=%.2fs | chars=%d",
                tag, llm_duration, len(response)
            )

            words = response.split(" ")
            for i, word in enumerate(words):
                yield word + (" " if i < len(words) - 1 else "")
                time.sleep(0.04)

        except Exception as e:
            _logger.error(
                "%sStream HATA | %s: %s", tag, type(e).__name__, str(e), exc_info=True
            )
            yield f"\n\nSistem Hatası: {str(e)}"

    def _clean_response(self, response: str) -> str:
        """Yapay zeka yanıtını Markdown kod bloklarından ve prefixlerden temizler."""
        response = re.sub(r'```python.*?```', '', response, flags=re.DOTALL)
        response = re.sub(r'```.*?```', '', response, flags=re.DOTALL)

        unwanted_prefixes = [
            "**Cevap:**", "Cevap:", "AI:", "HukukGPT Cevabı:",
            "Answer:", "HUKUKGPT CEVABI:", "Asistan:"
        ]

        for prefix in unwanted_prefixes:
            if response.strip().startswith(prefix):
                response = response.replace(prefix, "", 1).strip()

        response = re.sub(r'\n{3,}', '\n\n', response)
        return response.strip()

    def clear_history(self, session_id: str = "default") -> None:
        """Belirtilen oturumun hafızasını temizler."""
        self.memory.clear_session(session_id)

    def get_stats(self) -> Dict[str, Any]:
        """Zincir ve veritabanı istatistiklerini döndürür."""
        from database import get_vector_store
        vector_store = get_vector_store()

        return {
            "vector_store_stats": vector_store.get_collection_stats(),
            "llm_model": settings.LLM_MODEL_NAME,
            "embedding_model": settings.EMBEDDING_MODEL
        }


_chain_instance = None


def get_chain() -> HukukGPTChain:
    """Global HukukGPTChain instance'ını döndürür (Singleton pattern)."""
    global _chain_instance
    if _chain_instance is None:
        _chain_instance = HukukGPTChain()
    return _chain_instance