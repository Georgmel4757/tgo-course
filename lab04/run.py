"""Лабораторная 4. Оценка трёх режимов: zero-shot, few-shot и LoRA-адаптер.

Задание: assignments/04/README.md в репозитории курса.
Запуск: python lab04/run.py (полный прогон, 1000 примеров),
        python lab04/run.py --fast (24 примера для CI).
Адаптер обучается в lab04/train.ipynb и лежит в lab04/artifacts/adapter/.

Код разнесён по модулям lab04:
  common.py     — пути, константы, системный промпт, чат-шаблон, разбор ответа;
  data.py       — загрузка датасета и выбор few-shot примеров;
  evaluation.py — метрики, батчинг и генерация.

run.py остаётся точкой входа и реэкспортирует имена, которые использует
train.ipynb: MODEL_NAME, DATASET_NAME, SEED, build_messages, encode_chat,
load_georeview. Скрипт запускается из любой папки: все пути считаются от
папки этого файла. Если адаптера нет, оцениваются только zero-shot и few-shot,
а в metrics.json пишется пометка об отсутствии адаптера.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from common import (  # noqa: E402
    ADAPTER,
    ARTIFACTS,
    CLASSES,
    DATASET_NAME,
    MODEL_NAME,
    SEED,
    build_messages,
    encode_chat,
    log,
    parse_prediction,
)
from data import load_georeview, select_few_shot  # noqa: E402
from evaluation import compute_metrics, generate_mode  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Оценка zero-shot, few-shot и LoRA-адаптера")
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI: первые 24 примера")
    ap.add_argument("--data", type=str, default=None, help="папка с датасетом, сохранённым save_to_disk")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    torch.manual_seed(SEED)

    data_path = args.data or os.environ.get("LAB_DATA")
    log(f"[1/4] Данные: {data_path or DATASET_NAME}")
    dataset = load_georeview(data_path)
    test = dataset["test"].select(range(24 if args.fast else 1000))
    validation = dataset["validation"]

    log(f"[2/4] Модель {MODEL_NAME} ({device.type}, {dtype})")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=dtype, use_kernels=False).to(device)
    base_model.eval()

    adapter_available = (ADAPTER / "adapter_config.json").exists() and (ADAPTER / "adapter_model.safetensors").exists()
    if adapter_available:
        from peft import PeftModel

        model = PeftModel.from_pretrained(base_model, str(ADAPTER)).to(device)
        model.eval()
    else:
        model = base_model
        log("  ВНИМАНИЕ: адаптер не найден в artifacts/adapter/, оцениваются только zero-shot и few-shot")

    few_shot = select_few_shot(validation, tokenizer)
    log("  few-shot примеры: " + ", ".join(f"{ex['label']}: {ex['text'][:40]!r}" for ex in few_shot))

    texts = [row["text"] for row in test]
    labels = [int(row["label"]) + 1 for row in test]
    class_counts = {str(c): sum(1 for y in labels if y == c) for c in CLASSES}
    log(f"[3/4] Тест: {len(labels)} примеров, классы {class_counts}")

    zero_prompts = [encode_chat(tokenizer, build_messages(t)) for t in texts]
    few_prompts = [encode_chat(tokenizer, build_messages(t, few_shot)) for t in texts]
    log(
        f"  средняя длина промпта: zero-shot {sum(map(len, zero_prompts)) / len(zero_prompts):.1f} токенов, "
        f"few-shot {sum(map(len, few_prompts)) / len(few_prompts):.1f} токенов"
    )

    modes_to_run: list[tuple[str, list[list[int]], bool, int]] = [
        ("zero_shot", zero_prompts, False, 16),
        ("few_shot", few_prompts, False, 8),
    ]
    if adapter_available:
        modes_to_run.append(("adapter", zero_prompts, True, 16))

    raw_by_mode: dict[str, list[str]] = {}
    metrics_modes: dict[str, dict] = {}
    log(f"[4/4] Оценка режимов: {', '.join(m[0] for m in modes_to_run)}")
    for mode, prompts, adapter_enabled, max_bs in modes_to_run:
        raws, elapsed, peak_gb = generate_mode(
            model,
            tokenizer,
            prompts,
            device,
            adapter_enabled=adapter_enabled,
            max_bs=max_bs,
            max_tokens=2048,
            pad_id=pad_id,
        )
        preds = [parse_prediction(raw) for raw in raws]
        raw_by_mode[mode] = raws
        stats = compute_metrics(labels, preds)
        stats["sec_per_example"] = round(elapsed / len(labels), 4)
        stats["prompt_tokens"] = round(sum(len(p) for p in prompts) / len(prompts), 1)
        stats["peak_memory_gb"] = peak_gb
        metrics_modes[mode] = stats
        log(
            f"  {mode}: accuracy={stats['accuracy']:.4f} f1_macro={stats['f1_macro']:.4f} "
            f"mae={stats['mae_stars']} invalid={stats['invalid']} "
            f"sec/ex={stats['sec_per_example']} peak={peak_gb}GB"
        )

    # predictions.csv
    fieldnames = [
        "idx",
        "label",
        "zero_shot",
        "few_shot",
        "adapter",
        "raw_zero_shot",
        "raw_few_shot",
        "raw_adapter",
    ]
    with open(ARTIFACTS / "predictions.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i, label in enumerate(labels):
            row = {"idx": i, "label": label}
            for mode in ("zero_shot", "few_shot", "adapter"):
                if mode in raw_by_mode:
                    raw = raw_by_mode[mode][i]
                    pred = parse_prediction(raw)
                    row[mode] = "" if pred is None else pred
                    row[f"raw_{mode}"] = raw
                else:
                    row[mode] = ""
                    row[f"raw_{mode}"] = ""
            writer.writerow(row)

    metrics = {
        "model": MODEL_NAME,
        "dataset": DATASET_NAME,
        "n_test": len(labels),
        "fast": bool(args.fast),
        "device": device.type,
        "class_counts": class_counts,
        "few_shot_examples": few_shot,
        "modes": metrics_modes,
    }
    if not adapter_available:
        metrics["adapter_missing"] = True
        metrics["note"] = "адаптер не найден в artifacts/adapter/: оценены только zero-shot и few-shot"
    (ARTIFACTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log(f"Записаны {ARTIFACTS / 'metrics.json'} и {ARTIFACTS / 'predictions.csv'}")


if __name__ == "__main__":
    main()
