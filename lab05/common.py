"""Общие пути, константы и логирование для лабораторной 5."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
DATA = HERE / "data"

MODEL_NAME = "Qwen/Qwen3-0.6B"
ENCODER_NAME = "intfloat/multilingual-e5-small"
DATA_URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/"
DATA_FILES = ("corpus.json", "questions.json")

K = 5
MAX_NEW_TOKENS = 64
CHUNK_WORDS = 120
FAST_QUESTIONS = 10
REFUSAL = "нет данных"


def log(*args) -> None:
    print(*args, file=sys.stderr, flush=True)
