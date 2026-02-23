"""HukukGPT için Ollama tabanlı LLM (Large Language Model) arayüzü.

Qwen3 8B modelini LangChain uyumlu bir wrapper ile sarmalar.
Hibrit GPU/RAM desteği ile optimize edilmiştir.
"""

import requests
from langchain_ollama import OllamaLLM
from config.settings import settings


class HukukLLM:
    """Ollama üzerinden Qwen3 8B için optimize edilmiş LLM arayüzü."""

    def __init__(self, streaming: bool = False) -> None:
        self._check_ollama_connection()
        self._check_model_exists()

        self.llm = OllamaLLM(
            model=settings.LLM_MODEL_NAME,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=settings.LLM_TEMPERATURE,
            top_p=settings.LLM_TOP_P,
            top_k=settings.LLM_TOP_K,
            repeat_penalty=settings.LLM_REPETITION_PENALTY,
            num_predict=settings.LLM_MAX_NEW_TOKENS,
            num_gpu=settings.OLLAMA_NUM_GPU,
            num_thread=settings.OLLAMA_NUM_THREAD,
        )

    def _check_ollama_connection(self) -> None:
        """Ollama servisinin çalışıp çalışmadığını doğrular."""
        try:
            response = requests.get(f"{settings.OLLAMA_BASE_URL}/api/tags", timeout=5)
            response.raise_for_status()
        except requests.exceptions.RequestException:
            raise ConnectionError(
                f"Ollama servisine ({settings.OLLAMA_BASE_URL}) bağlanılamadı. "
                "Terminal'de 'ollama serve' komutunu çalıştırın."
            )

    def _check_model_exists(self) -> None:
        """Modelin Ollama'da yüklü olup olmadığını doğrular."""
        try:
            response = requests.get(f"{settings.OLLAMA_BASE_URL}/api/tags")
            models = response.json().get('models', [])
            model_names = [model['name'] for model in models]

            if settings.LLM_MODEL_NAME not in model_names:
                raise ValueError(
                    f"Model yüklü değil: {settings.LLM_MODEL_NAME}. "
                    f"İndirmek için terminalde: 'ollama pull {settings.LLM_MODEL_NAME}'"
                )
        except requests.exceptions.JSONDecodeError:
            pass  # JSON hatası alınırsa doğrulamayı atlayıp devam et

    def get_llm(self) -> OllamaLLM:
        """LangChain uyumlu OllamaLLM objesini döndürür."""
        return self.llm


_llm_instance = None


def get_llm(streaming: bool = False) -> HukukLLM:
    """Global LLM instance'ını döndürür (Singleton pattern)."""
    global _llm_instance
    if _llm_instance is None:
        _llm_instance = HukukLLM(streaming=streaming)
    return _llm_instance