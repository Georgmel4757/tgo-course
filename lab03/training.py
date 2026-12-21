"""Части 3-4. Обучение модели и образцы по шагам."""
from __future__ import annotations

import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import CONTEXT, LR, PROMPT, SEED, log
from generation import decode_ids, encode_text, generate, set_generation_state
from model import TinyLM


def batch_windows(token_tensor: torch.Tensor, starts: torch.Tensor, context: int, device):
    offsets = torch.arange(context + 1)
    idx = starts.unsqueeze(1) + offsets.unsqueeze(0)
    windows = token_tensor[idx]
    x = windows[:, :-1].to(device)
    y = windows[:, 1:].to(device)
    return x, y


def evaluate_windows(model: TinyLM, token_tensor: torch.Tensor, starts: torch.Tensor,
                     context: int, device) -> float:
    model.eval()
    total = 0.0
    n = 0
    with torch.inference_mode():
        for i in range(0, len(starts), 20):
            x, y = batch_windows(token_tensor, starts[i:i + 20], context, device)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))
            total += float(loss.item()) * len(starts[i:i + 20])
            n += len(starts[i:i + 20])
    model.train()
    return total / n


def train_model(train_ids: list[int], val_ids: list[int], vocab: list[str],
                token_to_id: dict[str, int], ranks: dict[tuple[str, str], int], fast: bool):
    steps = 200 if fast else 2000
    batch = 16 if fast else 32
    eval_every = 25 if fast else 100
    sample_steps = [0, 50, 100, steps] if fast else [0, 100, 500, steps]
    sample_steps = sorted(set(sample_steps))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)

    model = TinyLM(len(vocab)).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    set_generation_state(model, vocab, token_to_id, ranks, device)

    train_t = torch.tensor(train_ids, dtype=torch.long)
    val_t = torch.tensor(val_ids, dtype=torch.long)

    # фиксированные окна для оценки
    rng_val = np.random.default_rng(SEED + 1)
    val_starts = torch.tensor(
        rng_val.integers(0, len(val_ids) - CONTEXT - 1, size=20), dtype=torch.long
    )
    rng_train_eval = np.random.default_rng(SEED + 2)
    train_eval_starts = torch.tensor(
        rng_train_eval.integers(0, len(train_ids) - CONTEXT - 1, size=20), dtype=torch.long
    )
    rng = np.random.default_rng(SEED + 3)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)

    curve: list[dict] = []
    samples: list[dict] = []

    def make_sample(step: int) -> None:
        torch.manual_seed(SEED * 1000 + step)
        prompt_ids = encode_text(PROMPT)
        _, new_ids = generate(PROMPT, 60, temperature=0.8, top_p=None)
        text = decode_ids(prompt_ids + new_ids)
        samples.append({"step": step, "text": text})
        log(f"  образец шаг {step}: {text[:70]}...")

    # шаг 0: до первого обновления
    train_loss0 = evaluate_windows(model, train_t, train_eval_starts, CONTEXT, device)
    val_loss0 = evaluate_windows(model, val_t, val_starts, CONTEXT, device)
    curve.append({"step": 0, "train_loss": round(train_loss0, 4),
                  "val_loss": round(val_loss0, 4)})
    log(f"  шаг 0: train={train_loss0:.4f} val={val_loss0:.4f}")

    if 0 in sample_steps:
        make_sample(0)
        model.train()

    t0 = time.time()
    interval_sum = 0.0
    interval_n = 0
    for step in range(1, steps + 1):
        starts_np = rng.integers(0, len(train_ids) - CONTEXT - 1, size=batch)
        starts = torch.tensor(starts_np, dtype=torch.long)
        x, y = batch_windows(train_t, starts, CONTEXT, device)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        interval_sum += float(loss.item())
        interval_n += 1

        if step % eval_every == 0 or step == steps:
            train_loss = interval_sum / interval_n
            val_loss = evaluate_windows(model, val_t, val_starts, CONTEXT, device)
            curve.append({"step": step, "train_loss": round(train_loss, 4),
                          "val_loss": round(val_loss, 4)})
            log(f"  шаг {step}: train={train_loss:.4f} val={val_loss:.4f}")
            interval_sum = 0.0
            interval_n = 0

        if step in sample_steps:
            make_sample(step)
            model.train()

    train_minutes = round((time.time() - t0) / 60.0, 2)
    return model, device, curve, samples, n_params, steps, batch, train_minutes
