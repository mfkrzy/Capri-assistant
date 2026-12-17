"""Rota de saúde: confirma que o backend está no ar."""

from fastapi import APIRouter

from app.config import APP_NAME, APP_VERSION
from app.schemas.health import HealthResponse

router = APIRouter(tags=["saúde"])


@router.get("/health")
def health() -> HealthResponse:
    """Retorna o estado do backend. Não depende da LLM."""
    return HealthResponse(status="ok", app=APP_NAME, version=APP_VERSION)
