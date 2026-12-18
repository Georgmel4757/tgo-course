"""Общие константы, пути и вспомогательные функции для лабораторной 2."""
from __future__ import annotations

import gc
import json
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS_PATH = HERE / "corpus.txt"

CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
QWEN_MODEL = "Qwen/Qwen3-0.6B-Base"
E5_MODEL = "intfloat/multilingual-e5-small"

WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")
EN_WORD_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)*")


def log(*args) -> None:
    print(*args, file=sys.stderr, flush=True)


def write_json(name: str, obj) -> None:
    path = ARTIFACTS / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  записан {path.name}")


def free_memory(*objs) -> None:
    """Освободить видеопамять/память перед загрузкой следующей модели."""
    import torch

    for obj in objs:
        del obj
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_device_dtype():
    import torch

    if torch.cuda.is_available():
        return torch.device("cuda"), torch.float16
    return torch.device("cpu"), torch.float32


def ensure_corpus() -> str:
    if not CORPUS_PATH.exists() or CORPUS_PATH.stat().st_size == 0:
        log("скачиваю корпус «Война и мир»...")
        req = urllib.request.Request(CORPUS_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = resp.read()
        CORPUS_PATH.write_bytes(data)
    return CORPUS_PATH.read_text(encoding="utf-8")


def normalize_text(text: str) -> str:
    return text.lower().replace("ё", "е")
