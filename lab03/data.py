"""Часть 1. Данные: BPE-слияния из лабораторной 2 и поток токенов корпуса."""
from __future__ import annotations

import json
from pathlib import Path

from common import WORD_RE, normalize_text


def load_bpe(path: Path) -> tuple[list[list[str]], dict[tuple[str, str], int]]:
    if not path.exists():
        raise FileNotFoundError(
            f"нет файла слияний BPE {path}; сначала выполните lab02/run.py или укажите --bpe"
        )
    data = json.loads(path.read_text(encoding="utf-8"))
    merges = data["merges"]
    ranks: dict[tuple[str, str], int] = {}
    for i, (a, b) in enumerate(merges):
        ranks.setdefault((a, b), i)
    return merges, ranks


def apply_merges(word: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    """Применить слияния BPE к слову: жадно сливаем пару с наименьшим рангом."""
    sym = list(word) + ["</w>"]
    while len(sym) > 1:
        ranked = [(ranks[pair], i) for i, pair in enumerate(zip(sym, sym[1:])) if pair in ranks]
        if not ranked:
            break
        _, i = min(ranked)
        sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2:]
    return sym


def build_token_stream(corpus: str, ranks: dict[tuple[str, str], int]):
    """Корпус -> слова -> BPE-токены -> поток id; последние 10% слов — валидация."""
    norm = normalize_text(corpus)
    words = WORD_RE.findall(norm)
    n_train_words = int(0.9 * len(words))

    cache: dict[str, list[str]] = {}
    train_tokens: list[str] = []
    val_tokens: list[str] = []
    for idx, word in enumerate(words):
        toks = cache.get(word)
        if toks is None:
            toks = apply_merges(word, ranks)
            cache[word] = toks
        if idx < n_train_words:
            train_tokens.extend(toks)
        else:
            val_tokens.extend(toks)

    vocab = sorted(set(train_tokens) | set(val_tokens))
    token_to_id = {t: i for i, t in enumerate(vocab)}
    train_ids = [token_to_id[t] for t in train_tokens]
    val_ids = [token_to_id[t] for t in val_tokens]
    return vocab, token_to_id, train_ids, val_ids
