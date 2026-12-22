"""Метрики, батчинг и генерация для лабораторной 4."""
from __future__ import annotations

import time
from contextlib import nullcontext

import torch

from common import CLASSES, MAX_NEW_TOKENS


def compute_metrics(labels: list[int], preds: list[int | None]) -> dict:
    n = len(labels)
    accuracy = sum(1 for y, p in zip(labels, preds) if y == p) / n
    f1_per_class: dict[str, float] = {}
    f1_values: list[float] = []
    for c in CLASSES:
        tp = sum(1 for y, p in zip(labels, preds) if y == c and p == c)
        fp = sum(1 for y, p in zip(labels, preds) if y != c and p == c)
        fn = sum(1 for y, p in zip(labels, preds) if y == c and p != c)
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        f1_values.append(f1)
        f1_per_class[str(c)] = round(f1, 4)
    valid = [(y, p) for y, p in zip(labels, preds) if p is not None]
    mae = sum(abs(y - p) for y, p in valid) / len(valid) if valid else None
    return {
        "accuracy": round(accuracy, 4),
        "f1_macro": round(sum(f1_values) / len(CLASSES), 4),
        "f1_per_class": f1_per_class,
        "mae_stars": round(mae, 4) if mae is not None else None,
        "invalid": n - len(valid),
    }


def make_batches(prompts: list[list[int]], max_bs: int, max_tokens: int):
    """Батчи с ограничением по числу примеров и суммарной длине промптов."""
    batch: list[tuple[int, list[int]]] = []
    batch_tokens = 0
    for i, ids in enumerate(prompts):
        length = len(ids)
        if batch and (len(batch) >= max_bs or batch_tokens + length > max_tokens):
            yield batch
            batch = []
            batch_tokens = 0
        batch.append((i, ids))
        batch_tokens += length
    if batch:
        yield batch


def generate_mode(
    model,
    tokenizer,
    prompts: list[list[int]],
    device,
    *,
    adapter_enabled: bool,
    max_bs: int,
    max_tokens: int,
    pad_id: int,
) -> tuple[list[str], float, float | None]:
    """Жадная генерация (<=3 новых токенов) для всех промптов режима."""
    use_cuda = device.type == "cuda"
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    results: list[str] = [""] * len(prompts)
    ctx = nullcontext()
    if hasattr(model, "disable_adapter"):
        ctx = nullcontext() if adapter_enabled else model.disable_adapter()

    with torch.inference_mode(), ctx:
        for batch in make_batches(prompts, max_bs=max_bs, max_tokens=max_tokens):
            bsz = len(batch)
            width = max(len(ids) for _, ids in batch)
            input_ids = torch.full((bsz, width), pad_id, dtype=torch.long)
            attention_mask = torch.zeros((bsz, width), dtype=torch.long)
            for row, (_, ids) in enumerate(batch):
                start = width - len(ids)
                input_ids[row, start:] = torch.tensor(ids, dtype=torch.long)
                attention_mask[row, start:] = 1
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            output = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=pad_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = output[:, width:].cpu().tolist()
            for row, (idx, _) in enumerate(batch):
                raw = tokenizer.decode(new_tokens[row], skip_special_tokens=True).strip()
                results[idx] = raw.replace("\r", " ").replace("\n", " ")

    if use_cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak_gb: float | None
    if use_cuda:
        peak_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    else:
        try:
            import psutil

            peak_gb = round(psutil.Process().memory_info().rss / 1e9, 2)
        except Exception:
            peak_gb = None
    return results, elapsed, peak_gb
