"""Ferramentas de leitura sobre o sistema (não acessam arquivos do usuário)."""

import datetime as dt
import os
import platform
import shutil
from typing import Any

from pydantic import BaseModel, ConfigDict

from app.tools.base import Tool, ToolAccess

BYTES_PER_GIB: int = 1024**3
_WEEKDAYS_PT: tuple[str, ...] = (
    "segunda-feira", "terça-feira", "quarta-feira", "quinta-feira",
    "sexta-feira", "sábado", "domingo",
)


class NoArgs(BaseModel):
    """Ferramenta sem argumentos: qualquer campo enviado é recusado."""

    model_config = ConfigDict(extra="forbid")


def _current_datetime(_: NoArgs) -> dict[str, Any]:
    now = dt.datetime.now().astimezone()
    return {
        "date": now.strftime("%d/%m/%Y"),
        "time": now.strftime("%H:%M"),
        "weekday": _WEEKDAYS_PT[now.weekday()],
        "utc_offset": now.strftime("%z"),
        "iso": now.isoformat(timespec="seconds"),
    }


def _system_info(_: NoArgs) -> dict[str, Any]:
    system_drive = os.environ.get("SYSTEMDRIVE", "C:") + os.sep
    disk = shutil.disk_usage(system_drive)
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": platform.python_version(),
        "system_drive": system_drive,
        "disk_total_gib": round(disk.total / BYTES_PER_GIB, 1),
        "disk_free_gib": round(disk.free / BYTES_PER_GIB, 1),
    }


SYSTEM_TOOLS: tuple[Tool, ...] = (
    Tool(
        name="get_current_datetime",
        description="Retorna a data, a hora e o dia da semana atuais do computador.",
        args_model=NoArgs,
        access=ToolAccess.READ,
        handler=_current_datetime,
    ),
    Tool(
        name="get_system_info",
        description=(
            "Retorna o sistema operacional, a arquitetura, o número de núcleos da CPU, "
            "a versão do Python e o espaço total e livre no disco do sistema."
        ),
        args_model=NoArgs,
        access=ToolAccess.READ,
        handler=_system_info,
    ),
)
