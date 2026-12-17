"""Modelos do pedido e da resposta da rota de conversa."""

from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

from app.llm.prompts import Language


class ChatMessageIn(BaseModel):
    """Uma mensagem do histórico enviada pelo cliente."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class ChatRequest(BaseModel):
    """Pedido do POST /chat: idioma, histórico completo e modo de raciocínio."""

    language: Language
    messages: list[ChatMessageIn] = Field(min_length=1, max_length=50)
    enable_thinking: bool = False

    @model_validator(mode="after")
    def last_message_from_user(self) -> Self:
        if self.messages[-1].role != "user":
            raise ValueError("A última mensagem precisa ser do usuário.")
        return self


class ChatResponse(BaseModel):
    """Resposta do POST /chat, com o raciocínio separado e as métricas."""

    answer: str
    reasoning: str
    new_tokens: int
    seconds: float
    tokens_per_second: float
    hit_token_limit: bool
