"""Промпты, подсчёт токенов и разбор ответов для лабораторной 6."""
from __future__ import annotations

import json
import re

from common import MODEL_NAME, REFUSAL

JSON_PATTERN = re.compile(r"\{.*?\}", re.DOTALL)

RAG_SYSTEM = (
    "Ты — помощник, который отвечает на вопросы только по предложенным фрагментам "
    "материалов курса. Прочитай фрагменты и найди в них точный ответ. "
    "Ответь коротко: число, имя модели, название файла или термин. "
    "Ответь строго одной строкой JSON вида {\"answer\": \"...\", \"source\": N}. "
    "В поле source укажи номер фрагмента (от 1 до 5), из которого взят ответ. "
    "Если во фрагментах нет ответа, верни {\"answer\": \"нет данных\", \"source\": null}. "
    "Не придумывай ответ."
)

_TOKENIZER = None


def get_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(MODEL_NAME)
    return _TOKENIZER


def count_tokens(text: str) -> int:
    """Число токенов Qwen3 в тексте (без служебных токенов), как count_tokens из лабораторной 2."""
    tok = get_tokenizer()
    return len(tok(text, add_special_tokens=False)["input_ids"])


def format_fragments(fragments: list[str]) -> str:
    parts = []
    for number, fragment in enumerate(fragments, start=1):
        parts.append(f"[{number}]\n{fragment}")
    return "\n\n".join(parts)


def build_rag_messages(question: str, fragments: list[str]) -> list[dict]:
    user = (
        "Фрагменты:\n\n"
        + format_fragments(fragments)
        + "\n\nВопрос: "
        + question
        + "\n\nОтветь одной строкой JSON:"
    )
    return [
        {"role": "system", "content": RAG_SYSTEM},
        {"role": "user", "content": user},
    ]


def render_chat(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def parse_response(raw: str) -> tuple[str, int | None] | None:
    """(answer, source) из первой JSON-строки; None, если JSON не разобран."""
    match = JSON_PATTERN.search(raw or "")
    if match is None:
        return None
    try:
        parsed = json.loads(match.group())
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(parsed, dict):
        return None
    answer = parsed.get("answer")
    if not isinstance(answer, (str, int, float)) or isinstance(answer, bool):
        return None
    if not str(answer).strip():
        return None
    source = parsed.get("source")
    if not isinstance(source, int) or isinstance(source, bool):
        source = None
    return str(answer).strip(), source


def normalize(text: str) -> str:
    lowered = text.lower().replace("ё", "е")
    return "".join(symbol for symbol in lowered if symbol.isalnum())


def is_refusal(answer) -> bool:
    return answer is not None and normalize(REFUSAL) in normalize(answer)


def is_correct(answer: str, reference_answers: list[str]) -> bool:
    normalized = normalize(answer)
    return any(normalize(reference) in normalized for reference in reference_answers)


def outcome(question: dict, answer) -> str:
    if is_refusal(answer):
        return "refusal_correct" if not question["answerable"] else "refusal_wrong"
    if answer is not None and question["answerable"] and is_correct(answer, question["answers"]):
        return "correct"
    return "fabricated"
