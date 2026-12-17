"""Ponto de entrada do backend da Capri: carrega o modelo, cria o app FastAPI e registra as rotas."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import chat, health
from app.config import APP_NAME, APP_VERSION
from app.llm.loader import load_model
from app.llm.service import LLMService


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Carrega o modelo uma vez quando o servidor sobe; ele fica na GPU até o servidor parar."""
    app.state.llm = LLMService(load_model())
    yield


app = FastAPI(title=APP_NAME, version=APP_VERSION, lifespan=lifespan)
app.include_router(health.router)
app.include_router(chat.router)
