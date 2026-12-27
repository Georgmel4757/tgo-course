"""Лабораторная 5. Ответы по документам с проверкой.

Задание: assignments/05/README.md в репозитории курса.
Запуск: python lab05/run.py (полный прогон, 40 вопросов),
        python lab05/run.py --fast (первые 10 вопросов для CI).
Корпус и вопросы скрипт скачивает сам в lab05/data/.

Код разнесён по модулям lab05:
  common.py    — пути, константы, логирование;
  data.py      — загрузка данных и нарезка корпуса на фрагменты;
  retrieval.py — эмбеддинги e5 и поиск top-k;
  qa.py        — промпты, чат-шаблон, разбор ответов, нормализация, генерация;
  metrics.py   — метрики прогонов и проверки.
run.py остаётся точкой входа и собирает пайплайн целиком.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

from common import (
    ARTIFACTS,
    ENCODER_NAME,
    FAST_QUESTIONS,
    K,
    MODEL_NAME,
    REFUSAL,
    log,
)
from data import ensure_data, split_chunks
from metrics import compute_mode_metrics, compute_verifier_metrics
from qa import (
    build_no_search_messages,
    build_rag_messages,
    count_prompt_tokens,
    generate_one,
    is_refusal,
    parse_response,
    same_answer,
)
from retrieval import run_retrieval


def main() -> None:
    ap = argparse.ArgumentParser(description="Лабораторная 5: ответы по документам с проверкой")
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI: первые 10 вопросов")
    ap.add_argument("--data", type=str, default=None, help="папка с corpus.json и questions.json")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    # --- 1. Данные и фрагменты
    data_dir = ensure_data(args.data)
    corpus = json.loads((data_dir / "corpus.json").read_text(encoding="utf-8"))
    all_questions = sorted(
        json.loads((data_dir / "questions.json").read_text(encoding="utf-8")),
        key=lambda q: q["id"],
    )
    questions = all_questions[:FAST_QUESTIONS] if args.fast else all_questions
    questions_by_id = {q["id"]: q for q in questions}

    chunks = split_chunks(corpus["documents"])
    (ARTIFACTS / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    log(f"[1/5] Фрагментов: {len(chunks)}")

    # --- 2. Поиск
    retrieval = run_retrieval(chunks, questions)
    (ARTIFACTS / "retrieval.json").write_text(
        json.dumps(retrieval, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    top_by_id = {row["id"]: row["top"] for row in retrieval["questions"]}

    # --- 3. Модель Qwen
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    log(f"[3/5] Модель {MODEL_NAME} ({device.type}, {dtype})")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, dtype=dtype, use_kernels=False
    ).to(device)
    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    # --- 4. Три прогона
    log(f"[4/5] Прогоны: no_search, rag, rag_verified; вопросов {len(questions)}")
    answers: dict[int, dict] = {
        q["id"]: {
            "raw_no_search": "",
            "raw_rag": "",
            "raw_verifier": "",
            "no_search": "",
            "rag": "",
            "rag_source": "",
            "verdict": "",
            "rag_verified": "",
        }
        for q in questions
    }

    prompt_tokens_no_search: list[int] = []
    prompt_tokens_rag: list[int] = []
    prompt_tokens_verified: list[int] = []
    time_no_search = 0.0
    time_rag = 0.0
    time_verified = 0.0

    for question in questions:
        qid = question["id"]
        text = question["question"]

        # --- без поиска
        messages = build_no_search_messages(text)
        prompt_tokens_no_search.append(count_prompt_tokens(tokenizer, messages))
        raw, elapsed = generate_one(model, tokenizer, messages, device, pad_id)
        time_no_search += elapsed
        answers[qid]["raw_no_search"] = raw
        parsed = parse_response(raw)
        answers[qid]["no_search"] = parsed[0] if parsed else ""

        # --- с поиском
        top_ids = top_by_id[qid]
        fragments = [
            (
                f"{chunks[cid]['heading']}\n{chunks[cid]['text']}"
                if chunks[cid]["heading"]
                else chunks[cid]["text"]
            )
            for cid in top_ids
        ]
        messages = build_rag_messages(text, fragments)
        rag_prompt_tokens = count_prompt_tokens(tokenizer, messages)
        prompt_tokens_rag.append(rag_prompt_tokens)
        raw_rag, elapsed = generate_one(model, tokenizer, messages, device, pad_id)
        time_rag += elapsed
        time_verified += elapsed
        answers[qid]["raw_rag"] = raw_rag
        parsed_rag = parse_response(raw_rag)

        verified_tokens = rag_prompt_tokens
        if parsed_rag is None:
            answers[qid]["rag"] = ""
        else:
            answer_value, source = parsed_rag
            answers[qid]["rag"] = answer_value
            answers[qid]["rag_source"] = "" if source is None else str(source)
            if answer_value.strip() and not is_refusal(answer_value):
                # ответ проверяется только если source указывает на один из пяти фрагментов
                valid_source = (
                    isinstance(source, int)
                    and not isinstance(source, bool)
                    and 1 <= source <= len(fragments)
                )
                if valid_source:
                    verifier_messages = build_rag_messages(text, [fragments[source - 1]])
                    verified_tokens += count_prompt_tokens(tokenizer, verifier_messages)
                    raw_verifier, elapsed = generate_one(
                        model, tokenizer, verifier_messages, device, pad_id
                    )
                    time_verified += elapsed
                    answers[qid]["raw_verifier"] = raw_verifier
                    parsed_second = parse_response(raw_verifier)
                    second_answer = parsed_second[0] if parsed_second else ""
                    agreed = (
                        bool(second_answer)
                        and not is_refusal(second_answer)
                        and same_answer(answer_value, second_answer)
                    )
                    verdict = "да" if agreed else "нет"
                else:
                    verdict = "нет"
                answers[qid]["verdict"] = verdict
                answers[qid]["rag_verified"] = (
                    answer_value if verdict == "да" else REFUSAL
                )
            else:
                answers[qid]["rag_verified"] = answer_value
        prompt_tokens_verified.append(verified_tokens)
        log(
            f"  вопрос {qid}: no_search={answers[qid]['no_search']!r} "
            f"rag={answers[qid]['rag']!r} source={answers[qid]['rag_source']!r} "
            f"verdict={answers[qid]['verdict']!r}"
        )

    # --- 5. answers.csv
    columns = [
        "id", "answerable", "no_search", "rag", "rag_source", "verdict",
        "rag_verified", "raw_no_search", "raw_rag", "raw_verifier",
    ]
    rows: list[dict] = []
    for question in questions:
        qid = question["id"]
        item = answers[qid]
        rows.append(
            {
                "id": qid,
                "answerable": int(bool(question["answerable"])),
                "no_search": item["no_search"],
                "rag": item["rag"],
                "rag_source": item["rag_source"],
                "verdict": item["verdict"],
                "rag_verified": item["rag_verified"],
                "raw_no_search": item["raw_no_search"],
                "raw_rag": item["raw_rag"],
                "raw_verifier": item["raw_verifier"],
            }
        )
    with open(ARTIFACTS / "answers.csv", "w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    # --- метрики
    n = len(questions)
    modes = {}
    for mode, token_lists, elapsed in (
        ("no_search", prompt_tokens_no_search, time_no_search),
        ("rag", prompt_tokens_rag, time_rag),
        ("rag_verified", prompt_tokens_verified, time_verified),
    ):
        stats = compute_mode_metrics(rows, questions_by_id, mode)
        stats["prompt_tokens"] = round(sum(token_lists) / n, 1)
        stats["sec_per_question"] = round(elapsed / n, 3)
        modes[mode] = stats

    verifier = compute_verifier_metrics(rows, questions_by_id)

    chunk_words = [len(chunk["text"].split()) for chunk in chunks]
    metrics = {
        "model": MODEL_NAME,
        "encoder": ENCODER_NAME,
        "fast": bool(args.fast),
        "device": device.type,
        "k": K,
        "n_questions": n,
        "n_unanswerable": sum(1 for q in questions if not q["answerable"]),
        "n_chunks": len(chunks),
        "chunk_words_mean": round(sum(chunk_words) / len(chunk_words), 1),
        "chunk_words_max": max(chunk_words),
        "corpus_tokens": sum(len(tokenizer(c["text"], add_special_tokens=False)["input_ids"]) for c in chunks),
        "modes": modes,
        "verifier": verifier,
    }
    (ARTIFACTS / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    log("[5/5] Итог:")
    for mode, stats in modes.items():
        log(
            f"  {mode}: correct={stats['correct']:.4f} fabricated={stats['fabricated']:.4f} "
            f"refusal_correct={stats['refusal_correct']:.4f} "
            f"refusal_wrong={stats['refusal_wrong']:.4f} invalid={stats['invalid']} "
            f"prompt_tokens={stats['prompt_tokens']} sec/q={stats['sec_per_question']}"
        )
    log(f"  verifier: {verifier}")
    log(f"Записаны артефакты в {ARTIFACTS}")


if __name__ == "__main__":
    main()
