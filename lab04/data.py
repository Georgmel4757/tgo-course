"""Загрузка датасета Georeview и выбор few-shot примеров."""
from __future__ import annotations

from pathlib import Path

from common import DATASET_NAME


def load_georeview(data_path: str | None = None):
    """Загрузить набор из кэша Hugging Face или из папки save_to_disk."""
    if data_path:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"папка с сохранённым датасетом не найдена: {path}")
        from datasets import load_from_disk

        return load_from_disk(str(path))

    from datasets import load_dataset

    return load_dataset(DATASET_NAME)


def select_few_shot(validation, tokenizer, target_len: int = 50) -> list[dict]:
    """По одному примеру на класс из validation: ближайший по длине к target_len токенам.

    Выбор детерминирован и одинаков для всех запросов.
    """
    labels = validation["label"]
    chosen: list[dict] = []
    for c in range(5):
        indices = [i for i, y in enumerate(labels) if y == c]
        best = min(
            indices,
            key=lambda i: abs(
                len(tokenizer.encode(validation[i]["text"], add_special_tokens=False)) - target_len
            ),
        )
        chosen.append({"text": validation[best]["text"], "label": c + 1})
    return chosen
