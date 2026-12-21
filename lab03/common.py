"""Общие константы, пути и вспомогательные функции для лабораторной 3."""
from __future__ import annotations

import json
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE / "artifacts"
CORPUS_PATH = HERE / "corpus.txt"
DEFAULT_BPE = HERE.parent / "lab02" / "artifacts" / "bpe.json"

CORPUS_URL = (
    "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/"
    "master/books_before/WarAndPeace.txt"
)
WORD_RE = re.compile(r"[а-я]+(?:-[а-я]+)*")

PROMPT = "князь андрей"

D_MODEL = 128
N_LAYERS = 4
N_HEADS = 4
D_FF = 512
CONTEXT = 128
LR = 1e-3
SEED = 0


def log(*args) -> None:
    print(*args, file=sys.stderr, flush=True)


def write_json(name: str, obj) -> None:
    path = ARTIFACTS / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"  записан {path.name}")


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
