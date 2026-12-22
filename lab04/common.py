"""Общие константы и работа с промптом для лабораторной 4."""
from __future__ import annotations

import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
ADAPTER = ARTIFACTS / "adapter"

MODEL_NAME = "Qwen/Qwen3-0.6B"
DATASET_NAME = "mteb/GeoreviewClassification"
SEED = 0
CLASSES = [1, 2, 3, 4, 5]
MAX_NEW_TOKENS = 3

SYSTEM_PROMPT = (
    "Ты — эксперт по отзывам об организациях. Определи оценку автора от 1 до 5 звёзд: "
    "1 — очень плохо, 2 — плохо, 3 — средне, 4 — хорошо, 5 — отлично. "
    "Ответь только одной цифрой от 1 до 5."
)
USER_TEMPLATE = "Отзыв:\n{text}\n\nОценка одной цифрой:"


def log(*args) -> None:
    print(*args, file=sys.stderr, flush=True)


def user_content(text: str) -> str:
    return USER_TEMPLATE.format(text=text)


def build_messages(text: str, few_shot: list[dict] | None = None) -> list[dict]:
    """Диалог для чат-шаблона Qwen3.

    В few-shot примерах отзыв идёт репликой пользователя, цифра — репликой
    ассистента; последняя реплика пользователя — оцениваемый отзыв.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex in few_shot or []:
        messages.append({"role": "user", "content": user_content(ex["text"])})
        messages.append({"role": "assistant", "content": str(ex["label"])})
    messages.append({"role": "user", "content": user_content(text)})
    return messages


def encode_chat(tokenizer, messages: list[dict], add_generation_prompt: bool = True) -> list[int]:
    """Применить шаблон чата Qwen3 с выключенным режимом размышлений."""
    out = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        enable_thinking=False,
    )
    # В новых версиях transformers возвращается BatchEncoding, в старых — список id.
    if hasattr(out, "keys"):
        return list(out["input_ids"])
    return list(out)


def parse_prediction(raw: str) -> int | None:
    """Первая цифра 1–5 в ответе модели; иначе None (invalid)."""
    match = re.search(r"[1-5]", raw or "")
    return int(match.group()) if match else None
