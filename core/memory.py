"""HukukGPT için thread-safe (iş parçacığı güvenli) hafıza yönetim modülü.

Her kullanıcı oturumu (session) için izole edilmiş sohbet geçmişi yönetimi sağlar.
LangChain'in mesaj geçmişi soyutlamalarını kullanır.
"""

import threading
from typing import Dict

from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory


class HukukMemory:
    """Thread-safe oturum bazlı sohbet hafıza yöneticisi."""

    def __init__(self) -> None:
        self.store: Dict[str, ChatMessageHistory] = {}
        self._lock = threading.Lock()

    def get_session_history(self, session_id: str) -> BaseChatMessageHistory:
        """Bir oturum için sohbet geçmişini getirir veya yenisini oluşturur."""
        with self._lock:
            if session_id not in self.store:
                self.store[session_id] = ChatMessageHistory()
            return self.store[session_id]

    def clear_session(self, session_id: str) -> None:
        """Belirli bir oturumun sohbet geçmişini temizler."""
        with self._lock:
            if session_id in self.store:
                self.store[session_id].clear()

    def create_runnable_with_history(self, runnable):
        """Bir LangChain runnable objesini sohbet geçmişiyle sarar."""
        return RunnableWithMessageHistory(
            runnable,
            self.get_session_history,
            input_messages_key="question",
            history_messages_key="chat_history"
        )


_memory_instance = None


def get_memory() -> HukukMemory:
    """Global memory instance'ını döndürür (Singleton pattern)."""
    global _memory_instance
    if _memory_instance is None:
        _memory_instance = HukukMemory()
    return _memory_instance

