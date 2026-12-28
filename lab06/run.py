"""Лабораторная 6. Задание: assignments/06/README.md в репозитории курса.

Запуск: python lab06/run.py, для CI python lab06/run.py --fast.
Полный прогон запускает llama-server на трех файлах весов из lab06/models/ и пишет журнал запросов.
Быстрый режим сервер не запускает: он пересчитывает показатели по журналу lab06/artifacts/requests.jsonl.

Код разнесён по модулям lab06:
  common.py    — пути, константы, логирование;
  data.py      — загрузка корпуса и вопросов, разбиение на фрагменты;
  retrieval.py — эмбеддинги e5 и поиск top-k;
  qa.py        — токенизатор, промпт, чат-шаблон, разбор ответа и оценка;
  server.py    — llama-server, HTTP-поток, RSS и строка журнала;
  metrics.py   — показатели сервиса по журналу;
  run.py       — точка входа и сборка пайплайна.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime

from common import (
    ARTIFACTS,
    CTX_SIZE,
    K,
    MODELS,
    MODEL_FILES,
    VARIANTS,
    log,
)
from data import ensure_data, find_questions, split_chunks
from metrics import build_metrics, log_metrics
from qa import build_rag_messages, get_tokenizer, render_chat
from retrieval import run_retrieval
from server import (
    RssMonitor,
    ask_server,
    make_row,
    resolve_server,
    server_version,
    start_server,
    stop_server,
)


def full_run(args: argparse.Namespace, server: str) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)

    # --- 1. Данные и фрагменты
    data_dir = ensure_data(args.data)
    corpus = json.loads((data_dir / "corpus.json").read_text(encoding="utf-8"))
    questions = sorted(
        json.loads((data_dir / "questions.json").read_text(encoding="utf-8")),
        key=lambda q: q["id"],
    )
    questions_by_id = {q["id"]: q for q in questions}
    chunks = split_chunks(corpus["documents"])
    log(f"[1/5] Фрагментов: {len(chunks)}, вопросов: {len(questions)}")

    # --- 2. Поиск
    retrieval = run_retrieval(chunks, questions)
    retrieval_by_id = {row["id"]: row for row in retrieval["questions"]}

    # --- 3. Промпты с пятью фрагментами
    tokenizer = get_tokenizer()
    entries: list[dict] = []
    for question in questions:
        qid = question["id"]
        found = retrieval_by_id[qid]
        top_ids = found["top"]
        fragments = [
            (
                f"{chunks[cid]['heading']}\n{chunks[cid]['text']}"
                if chunks[cid]["heading"]
                else chunks[cid]["text"]
            )
            for cid in top_ids
        ]
        messages = build_rag_messages(question["question"], fragments)
        entries.append(
            {
                "id": qid,
                "top": top_ids,
                "scores": found["scores"],
                "prompt": render_chat(tokenizer, messages),
            }
        )
    log(f"[3/5] Промпты готовы: {len(entries)}")

    # --- 4. Три прогона на сервере
    version = server_version(server)
    log(f"[4/5] Сервер: {version or server}")
    journal_path = ARTIFACTS / "requests.jsonl"
    journal_rows: list[dict] = []
    variant_results: dict[str, dict] = {}

    with open(journal_path, "w", encoding="utf-8") as journal:
        for variant in VARIANTS:
            model_path = MODELS / MODEL_FILES[variant]
            file_bytes = model_path.stat().st_size
            log(f"  {variant}: запускаю llama-server ({model_path.name}, {file_bytes} байт)")
            proc, log_path = start_server(server, model_path)
            monitor = RssMonitor(proc.pid)
            try:
                monitor.start()
                warmup_entry = entries[0]
                for warmup, entry in [(True, warmup_entry)] + [(False, e) for e in entries]:
                    started = datetime.now().astimezone().isoformat(timespec="seconds")
                    raw, ttft, total = ask_server(entry["prompt"])
                    row = make_row(
                        variant=variant,
                        qid=entry["id"],
                        warmup=warmup,
                        top=entry["top"],
                        scores=entry["scores"],
                        prompt=entry["prompt"],
                        raw=raw,
                        ttft=ttft,
                        total=total,
                        started=started,
                    )
                    journal_rows.append(row)
                    journal.write(json.dumps(row, ensure_ascii=False) + "\n")
                    journal.flush()
                    if warmup:
                        log(f"    прогрев id={entry['id']}: ttft={row['ttft_sec']:.4f} total={row['total_sec']:.4f}")
                    elif entry["id"] % 10 == 0:
                        log(f"    вопрос {entry['id']}: ttft={row['ttft_sec']:.4f} total={row['total_sec']:.4f}")
            finally:
                rss_bytes = monitor.stop()
                stop_server(proc, log_path)
            variant_results[variant] = {
                "file": MODEL_FILES[variant],
                "file_bytes": file_bytes,
                "rss_bytes": rss_bytes,
            }
            log(f"  {variant}: готово, max RSS = {rss_bytes} байт")

    # --- 5. Показатели и сводка
    metrics = build_metrics(
        journal_rows,
        questions_by_id,
        variant_results,
        server=version,
        n_questions=len(questions),
        k=K,
        ctx_size=CTX_SIZE,
    )
    (ARTIFACTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log("[5/5] Итог:")
    log_metrics(metrics)
    log(f"Записаны артефакты в {ARTIFACTS}")


def fast_run(args: argparse.Namespace) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    journal_path = ARTIFACTS / "requests.jsonl"
    if not journal_path.exists():
        raise SystemExit(
            f"Нет файла {journal_path}. Сначала выполните полный прогон: python lab06/run.py"
        )
    journal_rows = [
        json.loads(line)
        for line in journal_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    metrics_path = ARTIFACTS / "metrics.json"
    previous: dict = {}
    if metrics_path.exists():
        try:
            previous = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            previous = {}
    previous_variants = previous.get("variants", {}) if isinstance(previous, dict) else {}

    # В CI папка data не закоммичена, а сеть может отдавать 503, поэтому
    # вопросы ищем локально: --data/LAB_DATA, lab06/data или тесты курса.
    found_questions = find_questions(args.data)
    if found_questions is not None:
        questions = sorted(found_questions, key=lambda q: q["id"])
        questions_by_id = {q["id"]: q for q in questions}
        n_questions = len(questions)
    else:
        questions_by_id = None
        n_questions = int(previous.get("n_questions", 40)) if isinstance(previous, dict) else 40
        log("[fast] questions.json не найден: доли качества берутся из прежнего metrics.json")

    variant_extra: dict[str, dict] = {}
    for variant in VARIANTS:
        prev_variant = previous_variants.get(variant, {}) if isinstance(previous_variants, dict) else {}
        if not any(
            row.get("variant") == variant and not row.get("warmup")
            for row in journal_rows
        ):
            raise SystemExit(f"В журнале нет запросов варианта {variant}: нужен полный прогон.")
        variant_extra[variant] = {
            "file": MODEL_FILES[variant],
            "file_bytes": int(prev_variant.get("file_bytes", 0)),
            "rss_bytes": int(prev_variant.get("rss_bytes", 0)),
        }

    metrics = build_metrics(
        journal_rows,
        questions_by_id,
        variant_extra,
        server=previous.get("server", "") if isinstance(previous, dict) else "",
        n_questions=n_questions,
        k=previous.get("k", K) if isinstance(previous, dict) else K,
        ctx_size=previous.get("ctx_size", CTX_SIZE) if isinstance(previous, dict) else CTX_SIZE,
        previous_variants=previous_variants if isinstance(previous_variants, dict) else None,
    )
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8")
    log("[fast] Показатели пересчитаны по журналу:")
    log_metrics(metrics)


def main() -> None:
    ap = argparse.ArgumentParser(description="Лабораторная 6: помощник как сервис")
    ap.add_argument("--fast", action="store_true", help="режим CI: пересчет показателей по журналу")
    ap.add_argument("--data", type=str, default=None, help="папка с corpus.json и questions.json")
    ap.add_argument("--server", type=str, default=None, help="путь к llama-server (или LAB_SERVER)")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    if args.fast:
        fast_run(args)
        return

    server_value = args.server or os.environ.get("LAB_SERVER") or "llama-server"
    server = resolve_server(server_value)
    missing = [
        str(MODELS / MODEL_FILES[variant])
        for variant in VARIANTS
        if not (MODELS / MODEL_FILES[variant]).is_file()
    ]
    if missing:
        raise SystemExit(
            "Не найдены файлы весов: " + ", ".join(missing)
            + ". Положите три GGUF-файла в lab06/models/."
        )
    full_run(args, server)


if __name__ == "__main__":
    main()
