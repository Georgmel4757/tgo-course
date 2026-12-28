"""Загрузка данных и разбиение корпуса на фрагменты для лабораторной 6."""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from pathlib import Path

from common import CHUNK_WORDS, DATA, DATA_FILES, DATA_URL, HERE, log

BLANK_LINE = re.compile(r"\n\s*\n")


def _download(url: str, path: Path, name: str) -> None:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=180) as resp:
                path.write_bytes(resp.read())
            return
        except Exception as exc:  # 503 у raw.githubusercontent.com бывает временным
            last_error = exc
            if attempt < 2:
                time.sleep(1 + attempt)
    raise RuntimeError(f"Не удалось скачать {name}: {last_error}") from last_error


def ensure_data(data_dir: str | None) -> Path:
    """Папка с corpus.json и questions.json: своя, --data или LAB_DATA; иначе скачать."""
    folder = Path(data_dir) if data_dir else Path(os.environ.get("LAB_DATA") or DATA)
    folder.mkdir(parents=True, exist_ok=True)
    for name in DATA_FILES:
        path = folder / name
        if path.exists() and path.stat().st_size > 0:
            continue
        log(f"скачиваю {name}...")
        _download(DATA_URL + name, path, name)
    return folder


def find_questions(data_dir: str | None = None) -> list[dict] | None:
    """Найти questions.json без сети: --data/LAB_DATA, lab06/data или тесты курса."""
    candidates: list[Path] = []
    if data_dir:
        candidates.append(Path(data_dir) / "questions.json")
    env_dir = os.environ.get("LAB_DATA")
    if env_dir:
        candidates.append(Path(env_dir) / "questions.json")
    candidates.append(DATA / "questions.json")
    candidates.append(HERE.parent / "tests" / "data" / "lab06" / "questions.json")
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return json.loads(path.read_text(encoding="utf-8"))
    return None


def split_chunks(documents: list[dict]) -> list[dict]:
    """Разбить документы на фрагменты по базовому правилу из задания."""
    chunks: list[dict] = []

    for document in documents:
        doc = document["doc"]
        text = document["text"].replace("\r\n", "\n").replace("\r", "\n")
        blocks = [b.strip() for b in BLANK_LINE.split(text) if b.strip()]
        heading = ""
        current: list[str] = []
        current_words = 0

        def flush() -> None:
            nonlocal current, current_words
            if current:
                chunks.append(
                    {
                        "id": len(chunks),
                        "doc": doc,
                        "heading": heading,
                        "text": "\n\n".join(current),
                    }
                )
                current = []
                current_words = 0

        for block in blocks:
            if block.startswith("#"):
                flush()
                heading = block.lstrip("#").strip()
                continue
            words = len(block.split())
            if words > CHUNK_WORDS:
                flush()
                chunks.append(
                    {
                        "id": len(chunks),
                        "doc": doc,
                        "heading": heading,
                        "text": block,
                    }
                )
                continue
            if current and current_words + words > CHUNK_WORDS:
                flush()
            current.append(block)
            current_words += words
        flush()

    return chunks
