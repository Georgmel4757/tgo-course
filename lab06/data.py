"""Загрузка данных и разбиение корпуса на фрагменты для лабораторной 6."""
from __future__ import annotations

import os
import re
import urllib.request
from pathlib import Path

from common import CHUNK_WORDS, DATA, DATA_FILES, DATA_URL, log

BLANK_LINE = re.compile(r"\n\s*\n")


def ensure_data(data_dir: str | None) -> Path:
    """Папка с corpus.json и questions.json: своя, --data или LAB_DATA; иначе скачать."""
    folder = Path(data_dir) if data_dir else Path(os.environ.get("LAB_DATA") or DATA)
    folder.mkdir(parents=True, exist_ok=True)
    for name in DATA_FILES:
        path = folder / name
        if path.exists() and path.stat().st_size > 0:
            continue
        log(f"скачиваю {name}...")
        req = urllib.request.Request(DATA_URL + name, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=180) as resp:
            path.write_bytes(resp.read())
    return folder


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
