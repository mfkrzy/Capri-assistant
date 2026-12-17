"""Serviço da LLM: guarda o modelo carregado e atende um pedido de geração por vez."""

import threading
from collections.abc import Sequence

from app.llm.generation import ChatMessage, GenerationResult, generate_reply
from app.llm.loader import LoadedModel
from app.llm.prompts import Language


class LLMService:
    """Ponto único de acesso ao modelo dentro do backend."""

    def __init__(self, loaded: LoadedModel) -> None:
        self._loaded = loaded
        self._lock = threading.Lock()

    def reply(
        self,
        history: Sequence[ChatMessage],
        language: Language,
        enable_thinking: bool = False,
    ) -> GenerationResult:
        """Gera a resposta. Pedidos simultâneos esperam na fila, um de cada vez na GPU."""
        with self._lock:
            return generate_reply(self._loaded, history, language, enable_thinking)
