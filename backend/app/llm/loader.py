r"""Carregamento do modelo de linguagem da Capri.

Este é o único lugar do backend que carrega o tokenizer e o modelo.

Teste isolado (com o venv ativado, dentro da pasta backend):
    python -m app.llm.loader
"""

import time
from dataclasses import dataclass

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from app.config import MODEL_DEVICE, MODEL_DTYPE, MODEL_ID, MODEL_REVISION

BYTES_PER_GIB: int = 1024**3


@dataclass(frozen=True)
class LoadedModel:
    """Tokenizer e modelo já carregados e prontos para inferência."""

    tokenizer: PreTrainedTokenizerBase
    model: PreTrainedModel


def resolve_dtype(name: str) -> torch.dtype:
    """Converte o nome do dtype da configuração (ex.: "bfloat16") em torch.dtype."""
    dtype = getattr(torch, name, None)
    if not isinstance(dtype, torch.dtype):
        raise ValueError(f"dtype inválido na configuração: {name!r}")
    return dtype


def load_model(
    model_id: str = MODEL_ID,
    revision: str = MODEL_REVISION,
    device: str = MODEL_DEVICE,
    dtype_name: str = MODEL_DTYPE,
) -> LoadedModel:
    """Carrega o tokenizer e o modelo no dispositivo configurado, em modo de inferência."""
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA não está disponível. Rode scripts\\check_gpu.py para diagnosticar."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        dtype=resolve_dtype(dtype_name),
        device_map=device,
        # Kernels do Hub (ex.: liger-kernels) dependem do Triton, que o PyTorch
        # não distribui para Windows. Usamos as operações padrão do PyTorch.
        use_kernels=False,
    )
    model.eval()
    return LoadedModel(tokenizer=tokenizer, model=model)


def _main() -> None:
    """Teste isolado: carrega o modelo e mostra versão, tempo, dtype, device e VRAM."""
    start = time.perf_counter()
    loaded = load_model()
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    print(f"Modelo ............: {MODEL_ID}")
    print(f"Versão (revision) .: {MODEL_REVISION}")
    print(f"Tempo de carga ....: {seconds:.1f} s")
    print(f"dtype / device ....: {loaded.model.dtype} / {loaded.model.device}")
    print(f"VRAM do modelo ....: {torch.cuda.memory_allocated() / BYTES_PER_GIB:.2f} GiB")
    print("\n[OK] app.llm.loader carregou o modelo.")


if __name__ == "__main__":
    _main()