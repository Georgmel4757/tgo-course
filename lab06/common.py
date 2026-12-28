"""Общие пути, константы и логирование для лабораторной 6."""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
DATA = HERE / "data"
MODELS = HERE / "models"

MODEL_NAME = "Qwen/Qwen3-0.6B"
ENCODER_NAME = "intfloat/multilingual-e5-small"
DATA_URL = "https://raw.githubusercontent.com/pmenshih/tgo-course/main/assignments/05/data/"
DATA_FILES = ("corpus.json", "questions.json")

K = 5
MAX_NEW_TOKENS = 64
CHUNK_WORDS = 120
REFUSAL = "нет данных"
CTX_SIZE = 4096
PORT = 8090

VARIANTS = ("bf16", "q8_0", "q4_k_m")
MODEL_FILES = {
    "bf16": "qwen3-0.6b-bf16.gguf",
    "q8_0": "qwen3-0.6b-q8_0.gguf",
    "q4_k_m": "qwen3-0.6b-q4_k_m.gguf",
}


def log(*args) -> None:
    print(*args, file=sys.stderr, flush=True)
