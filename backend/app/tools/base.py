"""Base do sistema de ferramentas: definição, registro e execução com validação."""

from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel, ValidationError


class ToolAccess(str, Enum):
    """Tipo de acesso da ferramenta. Ferramentas de escrita vão exigir confirmação do usuário."""

    READ = "read"
    WRITE = "write"


class ToolResult(BaseModel):
    """Resultado padronizado de qualquer ferramenta."""

    ok: bool
    tool: str
    data: dict[str, Any] | None = None
    error: str | None = None


@dataclass(frozen=True)
class Tool:
    """Uma ferramenta que a Capri pode usar."""

    name: str
    description: str
    args_model: type[BaseModel]
    access: ToolAccess
    handler: Callable[[Any], dict[str, Any]]


class ToolRegistry:
    """Guarda as ferramentas registradas e executa só essas, com argumentos validados."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"Ferramenta já registrada: {tool.name}")
        self._tools[tool.name] = tool

    def list_tools(self) -> list[Tool]:
        return list(self._tools.values())

    def execute(self, name: str, raw_args: dict[str, Any]) -> ToolResult:
        """Valida os argumentos e executa a ferramenta. Nunca lança exceção para quem chama."""
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(ok=False, tool=name, error="Ferramenta não registrada.")

        try:
            args = tool.args_model.model_validate(raw_args)
        except ValidationError as error:
            return ToolResult(
                ok=False,
                tool=name,
                error=f"Argumentos inválidos: {error.errors(include_url=False)}",
            )

        try:
            data = tool.handler(args)
        except Exception as error:  # a falha de uma ferramenta não pode derrubar o servidor
            return ToolResult(ok=False, tool=name, error=f"{type(error).__name__}: {error}")

        return ToolResult(ok=True, tool=name, data=data)
