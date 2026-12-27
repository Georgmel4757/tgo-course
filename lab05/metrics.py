"""Метрики прогонов и проверки ответов для лабораторной 5."""
from __future__ import annotations

from qa import outcome


def compute_mode_metrics(rows: list[dict], questions: dict, mode: str) -> dict:
    outcomes = [outcome(questions[int(row["id"])], row[mode]) for row in rows]
    answerable = sum(1 for row in rows if questions[int(row["id"])]["answerable"])
    unanswerable = len(rows) - answerable
    return {
        "correct": outcomes.count("correct") / answerable,
        "fabricated": outcomes.count("fabricated") / len(rows),
        "refusal_correct": outcomes.count("refusal_correct") / unanswerable,
        "refusal_wrong": outcomes.count("refusal_wrong") / answerable,
        "invalid": sum(1 for row in rows if not row[mode].strip()),
    }


def compute_verifier_metrics(rows: list[dict], questions: dict) -> dict:
    checked = 0
    flagged = 0
    flagged_fabricated = 0
    fabricated_checked = 0
    for row in rows:
        if not row["verdict"]:
            continue
        checked += 1
        is_fabricated = outcome(questions[int(row["id"])], row["rag"]) == "fabricated"
        fabricated_checked += int(is_fabricated)
        if row["verdict"] == "нет":
            flagged += 1
            flagged_fabricated += int(is_fabricated)
    return {
        "checked": checked,
        "flagged": flagged,
        "precision": round(flagged_fabricated / flagged, 4) if flagged else 0.0,
        "recall": round(flagged_fabricated / fabricated_checked, 4) if fabricated_checked else 0.0,
    }
