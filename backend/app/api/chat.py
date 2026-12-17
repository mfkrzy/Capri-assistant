"""Rota de conversa com a Capri."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request

from app.llm.generation import ChatMessage
from app.llm.service import LLMService
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(tags=["conversa"])


def get_llm(request: Request) -> LLMService:
    """Entrega o serviço da LLM criado quando o servidor subiu."""
    return request.app.state.llm


@router.post("/chat")
def chat(body: ChatRequest, llm: Annotated[LLMService, Depends(get_llm)]) -> ChatResponse:
    """Gera a próxima resposta da Capri para o histórico enviado."""
    history: list[ChatMessage] = [
        {"role": message.role, "content": message.content} for message in body.messages
    ]
    result = llm.reply(history, body.language, body.enable_thinking)
    return ChatResponse(
        answer=result.answer,
        reasoning=result.reasoning,
        new_tokens=result.new_tokens,
        seconds=result.seconds,
        tokens_per_second=result.tokens_per_second,
        hit_token_limit=result.hit_token_limit,
    )
