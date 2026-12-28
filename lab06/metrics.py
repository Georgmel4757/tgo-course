"""Показатели сервиса по журналу запросов для лабораторной 6."""
from __future__ import annotations

import math

from common import ENCODER_NAME, MODEL_NAME
from qa import is_refusal, outcome


def percentile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[math.ceil(share * len(ordered)) - 1]


def compute_variant_metrics(rows: list[dict], questions_by_id: dict) -> dict:
    n = len(rows)
    total_times = [row["total_sec"] for row in rows]
    outcomes = [outcome(questions_by_id[int(row["id"])], row["answer"]) for row in rows]
    answerable = sum(1 for row in rows if questions_by_id[int(row["id"])]["answerable"])
    unanswerable = n - answerable
    output_tokens = sum(row["output_tokens"] for row in rows)
    generation_time = sum(row["total_sec"] - row["ttft_sec"] for row in rows)
    return {
        "n_requests": n,
        "ttft_mean": round(sum(row["ttft_sec"] for row in rows) / n, 4),
        "total_mean": round(sum(total_times) / n, 4),
        "total_p95": round(percentile(total_times, 0.95), 4),
        "tokens_per_second": round(output_tokens / generation_time, 2) if generation_time > 0 else 0.0,
        "prompt_tokens_mean": round(sum(row["prompt_tokens"] for row in rows) / n, 1),
        "output_tokens_total": output_tokens,
        "refusal_rate": round(sum(1 for row in rows if is_refusal(row["answer"])) / n, 4),
        "correct": round(outcomes.count("correct") / answerable, 4) if answerable else 0.0,
        "fabricated": round(outcomes.count("fabricated") / n, 4),
        "refusal_correct": round(outcomes.count("refusal_correct") / unanswerable, 4) if unanswerable else 0.0,
        "refusal_wrong": round(outcomes.count("refusal_wrong") / answerable, 4) if answerable else 0.0,
        "invalid": sum(1 for row in rows if row["answer"] is None),
    }


def build_metrics(
    journal_rows: list[dict],
    questions_by_id: dict,
    variant_extra: dict[str, dict],
    *,
    server: str,
    n_questions: int,
    k: int,
    ctx_size: int,
    model: str = MODEL_NAME,
    encoder: str = ENCODER_NAME,
) -> dict:
    variants_metrics: dict[str, dict] = {}
    for variant, extra in variant_extra.items():
        working_rows = [
            row for row in journal_rows
            if row.get("variant") == variant and not row.get("warmup")
        ]
        stats = dict(extra)
        stats.update(compute_variant_metrics(working_rows, questions_by_id))
        variants_metrics[variant] = stats
    return {
        "model": model,
        "encoder": encoder,
        "server": server,
        "k": k,
        "ctx_size": ctx_size,
        "n_questions": n_questions,
        "variants": variants_metrics,
    }


def log_metrics(metrics: dict) -> None:
    from common import log

    for variant, stats in metrics["variants"].items():
        log(
            f"  {variant}: file_bytes={stats.get('file_bytes', 0)} "
            f"rss_bytes={stats.get('rss_bytes', 0)} n={stats['n_requests']} "
            f"ttft={stats['ttft_mean']:.4f} total={stats['total_mean']:.4f} "
            f"p95={stats['total_p95']:.4f} tps={stats['tokens_per_second']:.2f} "
            f"correct={stats['correct']:.4f} fabricated={stats['fabricated']:.4f} "
            f"refusal_correct={stats['refusal_correct']:.4f} "
            f"refusal_wrong={stats['refusal_wrong']:.4f} invalid={stats['invalid']}"
        )
