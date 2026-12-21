"""Лабораторная 3. Обучение языковой модели руками.

Задание: assignments/03/README.md в репозитории курса.
Запуск: python lab03/run.py (полный прогон), python lab03/run.py --fast (быстрый режим).
Слияния BPE берутся из lab02/artifacts/bpe.json (переопределяется флагом --bpe).

Скрипт только собирает части вместе; код разнесён по модулям lab03:
  common.py     — пути, константы, загрузка корпуса;
  data.py       — часть 1, BPE-слияния и поток токенов;
  model.py      — часть 2, модель TinyLM и ручное внимание;
  training.py   — часть 3-4, обучение и образцы по шагам;
  generation.py — часть 5, generate, температура, top-p, поиск цикла.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

# чтобы локальные модули находились при запуске из любой папки
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from common import (  # noqa: E402
    ARTIFACTS,
    CONTEXT,
    D_FF,
    D_MODEL,
    DEFAULT_BPE,
    LR,
    N_HEADS,
    N_LAYERS,
    PROMPT,
    SEED,
    ensure_corpus,
    log,
    write_json,
)
from data import build_token_stream, load_bpe  # noqa: E402
from generation import first_repeat, generate, set_generation_state  # noqa: E402
from training import train_model  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    ap.add_argument("--bpe", type=Path, default=DEFAULT_BPE, help="путь к bpe.json из lab02")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    corpus = ensure_corpus()
    merges, ranks = load_bpe(args.bpe)
    log(f"[1/5] Данные: BPE-слияний {len(merges)} из {args.bpe}")

    vocab, token_to_id, train_ids, val_ids = build_token_stream(corpus, ranks)
    log(f"  словарь {len(vocab)}, train-токенов {len(train_ids)}, val-токенов {len(val_ids)}")

    log(f"[2/5] Обучение: {'fast' if args.fast else 'full'} режим")
    model, device, curve, samples, n_params, steps, batch, train_minutes = train_model(
        train_ids, val_ids, vocab, token_to_id, ranks, args.fast
    )
    set_generation_state(model, vocab, token_to_id, ranks, device)

    config = {
        "vocab_size": len(vocab),
        "d_model": D_MODEL,
        "n_layers": N_LAYERS,
        "n_heads": N_HEADS,
        "d_ff": D_FF,
        "context": CONTEXT,
        "n_params": n_params,
        "steps": steps,
        "batch": batch,
        "lr": LR,
        "seed": SEED,
        "train_tokens": len(train_ids),
        "val_tokens": len(val_ids),
        "bpe_merges": len(merges),
        "train_minutes": train_minutes,
        "device": device.type,
    }
    write_json("tiny_config.json", config)
    log(f"  параметров {n_params}, обучение {train_minutes} мин на {device.type}")

    # train_curve.csv
    with open(ARTIFACTS / "train_curve.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "train_loss", "val_loss"])
        writer.writeheader()
        for row in curve:
            writer.writerow(row)
    log("  записан train_curve.csv")

    # samples.json
    write_json("samples.json", {
        "prompt": PROMPT,
        "temperature": 0.8,
        "samples": samples,
    })

    # generation.json
    max_new_tokens = 40 if args.fast else 80
    modes = [
        ("greedy", 0.0, None),
        ("t0.7", 0.7, None),
        ("t1.5", 1.5, None),
        ("top_p0.9", 1.0, 0.9),
    ]
    runs = []
    log("[5/5] Генерация в четырёх режимах")
    for i, (name, temperature, top_p) in enumerate(modes):
        torch.manual_seed(SEED + 100 + i)
        text, ids = generate(PROMPT, max_new_tokens, temperature=temperature, top_p=top_p)
        run = {
            "name": name,
            "temperature": temperature,
            "top_p": top_p,
            "text": text,
            "ids": ids,
            "n_tokens": len(ids),
        }
        if name == "greedy":
            run["loop_start"] = first_repeat(ids)
        runs.append(run)
        log(f"  {name}: {text[:70]}... (loop_start={run.get('loop_start')})")

    write_json("generation.json", {
        "model": "tiny",
        "prompt": PROMPT,
        "max_new_tokens": max_new_tokens,
        "runs": runs,
    })
    log("готово")


if __name__ == "__main__":
    main()
