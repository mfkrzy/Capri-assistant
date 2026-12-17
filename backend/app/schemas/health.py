"""Modelos de resposta da rota de saúde."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    """Resposta do GET /health."""

    status: Literal["ok"]
    app: str
    version: str
