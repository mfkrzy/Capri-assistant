r"""Geração de respostas da Capri com o SmolLM3-3B.

Monta o prompt (system prompt no idioma escolhido + histórico), gera a resposta
e separa o raciocínio (<think>...</think>) do texto final.

Teste isolado (com o venv ativado, dentro da pasta backend):
    python -m app.llm.generation
"""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict

import torch

from app.config import (
    GENERATION_TEMPERATURE,
    GENERATION_TOP_P,
    MAX_NEW_TOKENS_NO_THINKING,
    MAX_NEW_TOKENS_THINKING,
)
from app.llm.loader import LoadedModel, load_model
from app.llm.prompts import (
    LANGUAGE_QUESTION,
    LANGUAGE_REMINDERS,
    SYSTEM_PROMPTS,
    Language,
    parse_language_choice,
)

THINK_START: str = "<think>"
THINK_END: str = "</think>"


class ChatMessage(TypedDict):
    """Uma mensagem do histórico da conversa."""

    role: Literal["user", "assistant"]
    content: str


@dataclass(frozen=True)
class GenerationResult:
    """Resposta gerada, com o raciocínio separado e as métricas."""

    answer: str
    reasoning: str
    new_tokens: int
    seconds: float
    hit_token_limit: bool

    @property
    def tokens_per_second(self) -> float:
        return self.new_tokens / self.seconds if self.seconds > 0 else 0.0


def split_reasoning(text: str) -> tuple[str, str]:
    """Separa o texto gerado em (raciocínio, resposta).

    - Com </think>: o que vem antes é raciocínio; o que vem depois é a resposta.
    - Com <think> sem </think>: a geração parou no meio do raciocínio; não há resposta.
    - Sem tags: tudo é resposta.
    """
    if THINK_END in text:
        before, after = text.split(THINK_END, 1)
        return before.replace(THINK_START, "").strip(), after.strip()
    if THINK_START in text:
        return text.split(THINK_START, 1)[1].strip(), ""
    return "", text.strip()


def build_messages(history: Sequence[ChatMessage], language: Language) -> list[dict[str, str]]:
    """Monta as mensagens para o chat template: system prompt + histórico.

    A última mensagem do usuário recebe um lembrete do idioma. As mensagens
    são cópias, então o histórico original não é alterado.
    """
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPTS[language]}]
    messages.extend({"role": m["role"], "content": m["content"]} for m in history)
    messages[-1]["content"] += f"\n\n({LANGUAGE_REMINDERS[language]})"
    return messages


def generate_reply(
    loaded: LoadedModel,
    history: Sequence[ChatMessage],
    language: Language,
    enable_thinking: bool = False,
) -> GenerationResult:
    """Gera a próxima resposta da Capri no idioma escolhido.

    O histórico deve terminar com uma mensagem do usuário.
    """
    if not history or history[-1]["role"] != "user":
        raise ValueError("O histórico precisa terminar com uma mensagem do usuário.")

    inputs = loaded.tokenizer.apply_chat_template(
        build_messages(history, language),
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        return_tensors="pt",
        return_dict=True,
    ).to(loaded.model.device)
    prompt_length = inputs["input_ids"].shape[-1]
    max_new_tokens = MAX_NEW_TOKENS_THINKING if enable_thinking else MAX_NEW_TOKENS_NO_THINKING

    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.inference_mode():
        output_ids = loaded.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=GENERATION_TEMPERATURE,
            top_p=GENERATION_TOP_P,
        )
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start

    new_ids = output_ids[0, prompt_length:]
    new_tokens = int(new_ids.shape[-1])
    text = loaded.tokenizer.decode(
        new_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )
    reasoning, answer = split_reasoning(text)

    return GenerationResult(
        answer=answer,
        reasoning=reasoning,
        new_tokens=new_tokens,
        seconds=seconds,
        hit_token_limit=new_tokens >= max_new_tokens,
    )


def _ask_language() -> Language:
    """Pergunta no terminal em qual idioma a Capri deve responder, até receber uma escolha válida."""
    while True:
        choice = parse_language_choice(input(f"{LANGUAGE_QUESTION}\n> "))
        if choice is not None:
            return choice
        print("Não entendi. Responda 'português' ou 'inglês'. / Please answer 'Portuguese' or 'English'.")


def _print_result(title: str, result: GenerationResult) -> None:
    """Exibe a resposta, o tamanho do raciocínio e as métricas de uma geração."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")
    print(f"Raciocínio: {len(result.reasoning)} caracteres")
    print(f"Resposta  : {result.answer}")
    print(f"--- {result.new_tokens} tokens em {result.seconds:.1f} s "
          f"({result.tokens_per_second:.1f} tokens/s)")
    if result.hit_token_limit:
        print("--- [AVISO] Atingiu o limite de tokens; a resposta pode estar cortada.")
    if THINK_START in result.answer or THINK_END in result.answer:
        print("--- [ERRO] Sobrou tag <think> na resposta.")


def _main() -> None:
    """Testes isolados: escolha de idioma, pergunta em português e conversa em inglês."""
    language = _ask_language()
    print(f"Idioma escolhido: {language}")

    print("\nCarregando o modelo...")
    loaded = load_model()

    # Pergunta em português: com "en" escolhido, testa a direção português → inglês.
    question: list[ChatMessage] = [
        {
            "role": "user",
            "content": "Tenho 3 caixas com 12 maçãs cada e dei 7 maçãs para um amigo. "
                       "Quantas maçãs sobraram? Explique de forma curta.",
        },
    ]
    _print_result("COM RACIOCÍNIO", generate_reply(loaded, question, language, enable_thinking=True))
    _print_result("SEM RACIOCÍNIO", generate_reply(loaded, question, language))

    # Conversa em inglês: com "pt" escolhido, testa a direção inglês → português.
    history: list[ChatMessage] = [
        {"role": "user", "content": "Hi! My name is Ana and I live in Curitiba."},
        {"role": "assistant", "content": "Nice to meet you, Ana! How can I help you today?"},
        {"role": "user", "content": "What is my name and which city do I live in?"},
    ]
    _print_result("HISTÓRICO EM INGLÊS (sem raciocínio)", generate_reply(loaded, history, language))

    print("\n[OK] app.llm.generation concluiu os testes.")


if __name__ == "__main__":
    _main()