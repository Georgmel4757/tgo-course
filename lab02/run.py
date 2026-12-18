"""Лабораторная 2. Трансформер руками: токены, векторы, внимание.

Задание: assignments/02/README.md в репозитории курса.
Запуск: python lab02/run.py (полный прогон), python lab02/run.py --fast (быстрый режим).

Скрипт только собирает части вместе; код разнесён по модулям lab02:
  common.py        — пути, константы, загрузка корпуса, вспомогательные функции;
  bpe.py           — часть 1, собственный BPE;
  token_budget.py  — часть 2, токенизатор Qwen3 и бюджет контекста (count_tokens);
  retrieval.py     — часть 3, векторы и поиск по корпусу (search);
  attention.py     — часть 4, карта внимания и размывание инструкции.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

# чтобы локальные модули находились при запуске из любой папки
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from attention import run_attention_map, run_dilution  # noqa: E402
from bpe import run_bpe  # noqa: E402
from common import ARTIFACTS, ensure_corpus, log  # noqa: E402
from retrieval import run_search, search  # noqa: E402, F401
from token_budget import count_tokens, run_tokens_per_word  # noqa: E402, F401


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="быстрый режим для CI")
    args = ap.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    corpus = ensure_corpus()

    run_bpe(corpus, args.fast)
    run_tokens_per_word(corpus)
    run_search(corpus, args.fast)
    run_attention_map()
    run_dilution(corpus, args.fast)
    log("готово")


if __name__ == "__main__":
    main()
