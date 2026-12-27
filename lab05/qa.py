"""Промпты, разбор ответов, нормализация и генерация для лабораторной 5."""
from __future__ import annotations

import json
import re
import time

from common import MAX_NEW_TOKENS, REFUSAL

JSON_PATTERN = re.compile(r"\{.*?\}", re.DOTALL)

NO_SEARCH_SYSTEM = (
    "Ты — помощник по материалам курса о больших языковых моделях. "
    "Ответь на вопрос коротко: число, имя модели, название файла или термин. "
    "Ответь строго одной строкой JSON вида {\"answer\": \"...\", \"source\": null}. "
    "В поле answer — короткий ответ. Если ты не знаешь ответа, верни "
    "{\"answer\": \"нет данных\", \"source\": null}."
)

RAG_SYSTEM = (
    "Ты — помощник, который отвечает на вопросы только по предложенным фрагментам "
    "материалов курса. Прочитай фрагменты и найди в них точный ответ. "
    "Ответь коротко: число, имя модели, название файла или термин. "
    "Ответь строго одной строкой JSON вида {\"answer\": \"...\", \"source\": N}. "
    "В поле source укажи номер фрагмента (от 1 до 5), из которого взят ответ. "
    "Если во фрагментах нет ответа, верни {\"answer\": \"нет данных\", \"source\": null}. "
    "Не придумывай ответ."
)


def build_no_search_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": NO_SEARCH_SYSTEM},
        {"role": "user", "content": question},
    ]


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


def encode_chat(tokenizer, messages: list[dict]) -> list[int]:
    out = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if hasattr(out, "keys"):
        return list(out["input_ids"])
    return list(out)


def render_chat(tokenizer, messages: list[dict]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def count_prompt_tokens(tokenizer, messages: list[dict]) -> int:
    return len(tokenizer(render_chat(tokenizer, messages), add_special_tokens=False)["input_ids"])


def parse_response(raw: str) -> tuple[str, object] | None:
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
    source = parsed.get("source")
    if isinstance(source, bool):
        source = None
    elif isinstance(source, float) and source.is_integer():
        source = int(source)
    elif isinstance(source, str):
        stripped = source.strip()
        source = int(stripped) if stripped.isdigit() else (stripped or None)
    return str(answer).strip(), source


def normalize(text: str) -> str:
    lowered = text.lower().replace("ё", "е")
    return "".join(symbol for symbol in lowered if symbol.isalnum())


def is_refusal(answer: str) -> bool:
    return normalize(REFUSAL) in normalize(answer)


def same_answer(first: str, second: str) -> bool:
    first_normalized = normalize(first)
    second_normalized = normalize(second)
    if not first_normalized or not second_normalized:
        return False
    return first_normalized in second_normalized or second_normalized in first_normalized


def outcome(question: dict, answer: str) -> str:
    if answer.strip() and is_refusal(answer):
        return "refusal_correct" if not question["answerable"] else "refusal_wrong"
    normalized = normalize(answer)
    matches = [ref for ref in question["answers"] if normalize(ref) in normalized]
    if answer.strip() and question["answerable"] and matches:
        return "correct"
    return "fabricated"


def generate_one(model, tokenizer, messages: list[dict], device, pad_id: int) -> tuple[str, float]:
    import torch

    ids = encode_chat(tokenizer, messages)
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=pad_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    if use_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    new_tokens = output[0, len(ids):].cpu().tolist()
    raw = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    raw = raw.replace("\r", " ").replace("\n", " ")
    return raw, elapsed
