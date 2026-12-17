r"""Montagem do registro padrão de ferramentas da Capri.

Teste isolado (com o venv ativado, dentro da pasta backend):
    python -m app.tools.registry
"""

import json
from typing import Any

from app.tools.base import ToolRegistry
from app.tools.system_tools import SYSTEM_TOOLS


def build_default_registry() -> ToolRegistry:
    """Cria o registro com todas as ferramentas disponíveis."""
    registry = ToolRegistry()
    for tool in SYSTEM_TOOLS:
        registry.register(tool)
    return registry


def _main() -> None:
    registry = build_default_registry()

    print("Ferramentas registradas:")
    for tool in registry.list_tools():
        print(f"- {tool.name} [{tool.access.value}]: {tool.description}")

    calls: tuple[tuple[str, dict[str, Any]], ...] = (
        ("get_current_datetime", {}),
        ("get_system_info", {}),
        ("get_system_info", {"path": "C:\\"}),
        ("delete_everything", {}),
    )
    for name, args in calls:
        result = registry.execute(name, args)
        print(f"\n{name} {args} ->")
        print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    _main()
