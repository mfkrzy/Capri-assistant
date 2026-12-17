"""Configurações gerais da Capri (valores fixos por enquanto)."""

APP_NAME: str = "Capri"
APP_VERSION: str = "0.1.0"

# Modelo de linguagem (validado na Fase 1: BF16 na GPU).
MODEL_ID: str = "HuggingFaceTB/SmolLM3-3B"
# Commit fixo do repositório do modelo, para ele não mudar sozinho quando sair versão nova.
MODEL_REVISION: str = "a07cc9a04f16550a088caea529712d1d335b0ac1"
MODEL_DEVICE: str = "cuda"
MODEL_DTYPE: str = "bfloat16"

# Geração (temperature e top_p recomendados no model card do SmolLM3).
GENERATION_TEMPERATURE: float = 0.6
GENERATION_TOP_P: float = 0.95
MAX_NEW_TOKENS_THINKING: int = 2048
MAX_NEW_TOKENS_NO_THINKING: int = 512