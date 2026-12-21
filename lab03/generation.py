"""Часть 5. Генерация руками: жадный выбор, температура, top-p."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from common import WORD_RE, normalize_text
from data import apply_merges

_MODEL = None
_TOKEN_TO_ID: dict[str, int] = {}
_ID_TO_TOKEN: list[str] = []
_RANKS: dict[tuple[str, str], int] = {}
_DEVICE = torch.device("cpu")


def set_generation_state(model, vocab: list[str], token_to_id: dict[str, int],
                         ranks: dict[tuple[str, str], int], device) -> None:
    """Задать модель и словарь для функции generate."""
    global _MODEL, _TOKEN_TO_ID, _ID_TO_TOKEN, _RANKS, _DEVICE
    _MODEL = model
    _TOKEN_TO_ID = token_to_id
    _ID_TO_TOKEN = vocab
    _RANKS = ranks
    _DEVICE = device


def encode_text(text: str) -> list[int]:
    """Текст -> id токенов своим BPE (текст нормализуется, как корпус)."""
    norm = normalize_text(text)
    ids: list[int] = []
    for word in WORD_RE.findall(norm):
        for tok in apply_merges(word, _RANKS):
            if tok in _TOKEN_TO_ID:
                ids.append(_TOKEN_TO_ID[tok])
    return ids


def decode_ids(ids: list[int]) -> str:
    """id токенов -> текст по маркерам конца слова </w>."""
    text = "".join(_ID_TO_TOKEN[i] for i in ids)
    return text.replace("</w>", " ").strip()


def _sample_next(logits: torch.Tensor, temperature: float, top_p: float | None) -> int:
    if temperature <= 0:
        return int(torch.argmax(logits).item())

    logits = logits / temperature
    if top_p is not None and top_p < 1.0:
        probs = F.softmax(logits, dim=-1)
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        remove = cumulative > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_probs = sorted_probs.clone()
        sorted_probs[remove] = 0.0
        probs = torch.zeros_like(probs).scatter_(0, sorted_idx, sorted_probs)
        probs = probs / probs.sum()
    else:
        probs = F.softmax(logits, dim=-1)

    probs = probs.cpu()
    return int(torch.multinomial(probs, num_samples=1).item())


def generate(prompt: str, max_new_tokens: int, temperature: float = 1.0,
             top_p: float | None = None):
    """Сгенерировать max_new_tokens токенов после затравки.

    Возвращает (текст только новых токенов, список id новых токенов).
    temperature == 0 означает жадный выбор; top_p включает nucleus-сэмплирование.
    """
    if _MODEL is None:
        raise RuntimeError("модель ещё не обучена")
    prompt_ids = encode_text(prompt)
    ids = list(prompt_ids)

    _MODEL.eval()
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            window = ids[-_MODEL.context:]
            x = torch.tensor([window], dtype=torch.long, device=_DEVICE)
            logits = _MODEL(x)[0, -1, :].float().cpu()
            next_id = _sample_next(logits, temperature, top_p)
            ids.append(next_id)

    new_ids = ids[len(prompt_ids):]
    return decode_ids(new_ids), new_ids


def first_repeat(ids: list[int], n: int = 4):
    """Позиция первой повторно встретившейся n-граммы (или None)."""
    seen: set[tuple[int, ...]] = set()
    for i in range(n, len(ids) + 1):
        gram = tuple(ids[i - n:i])
        if gram in seen:
            return i - n
        seen.add(gram)
    return None
