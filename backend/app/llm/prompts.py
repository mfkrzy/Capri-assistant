"""Prompts da Capri e escolha do idioma de resposta."""

import re
from typing import Literal

Language = Literal["pt", "en"]

# Não coloque /think nem /no_think aqui: essas flags no system prompt têm
# prioridade sobre o parâmetro enable_thinking do chat template.
SYSTEM_PROMPTS: dict[Language, str] = {
    "pt": (
        "Você é a Capri, uma assistente pessoal. "
        "Responda sempre em português do Brasil, mesmo que o usuário escreva em outro idioma."
    ),
    "en": (
        "You are Capri, a personal assistant. "
        "Always answer in English, even if the user writes in another language."
    ),
}

# Lembrete anexado à última mensagem do usuário, só no prompt enviado ao modelo.
# Formato bilíngue escolhido por diagnóstico: 10 de 10 respostas no idioma certo,
# contra 1 de 5 do lembrete curto e 8 de 10 do lembrete forte só em inglês.
LANGUAGE_REMINDERS: dict[Language, str] = {
    "pt": (
        "Importante: escreva toda a resposta em português do Brasil. "
        "/ Important: write your entire answer in Brazilian Portuguese."
    ),
    "en": (
        "Important: write your entire answer in English. "
        "/ Importante: responda somente em inglês."
    ),
}

LANGUAGE_QUESTION: str = (
    "Você quer que eu responda em português ou inglês? "
    "/ Do you want me to answer in Portuguese or English?"
)

_LANGUAGE_WORDS: dict[str, Language] = {
    "pt": "pt",
    "pt-br": "pt",
    "portugues": "pt",
    "português": "pt",
    "portuguese": "pt",
    "en": "en",
    "ingles": "en",
    "inglês": "en",
    "english": "en",
}


def parse_language_choice(text: str) -> Language | None:
    """Interpreta a escolha do usuário ("português", "quero em inglês", "en"...).

    Retorna None se nenhum idioma for reconhecido ou se os dois aparecerem.
    """
    words = set(re.findall(r"[\w-]+", text.lower()))
    found = {language for word, language in _LANGUAGE_WORDS.items() if word in words}
    return found.pop() if len(found) == 1 else None