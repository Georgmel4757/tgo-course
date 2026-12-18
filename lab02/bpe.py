"""Часть 1. Собственный BPE-токенизатор."""
from __future__ import annotations

from collections import Counter, defaultdict

from common import WORD_RE, log, normalize_text, write_json


def train_bpe(words_freq: dict[str, int], num_merges: int) -> list[list[str]]:
    """Классический BPE: на каждом шаге сливаем самую частую пару соседних символов.

    words_freq — словарь «слово -> частота» (только слова не ниже порога).
    Символы слова — буквы плюс маркер конца слова </w>.
    """
    words = list(words_freq.keys())
    freqs = [words_freq[w] for w in words]
    vocab = [list(w) + ["</w>"] for w in words]

    pair_counts: Counter = Counter()
    pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)
    for idx, syms in enumerate(vocab):
        f = freqs[idx]
        for pair, c in Counter(zip(syms, syms[1:])).items():
            pair_counts[pair] += c * f
            pair_to_words[pair].add(idx)

    merges: list[list[str]] = []
    for _ in range(num_merges):
        if not pair_counts:
            break
        # самая частая пара; при равенстве частот — лексикографически первая
        best = min(pair_counts, key=lambda p: (-pair_counts[p], p))
        a, b = best
        merged = a + b

        affected = list(pair_to_words.pop(best, ()))
        for idx in affected:
            syms = vocab[idx]
            f = freqs[idx]

            # убрать старые пары этого слова
            for p, c in Counter(zip(syms, syms[1:])).items():
                pair_counts[p] -= c * f
                if pair_counts[p] <= 0:
                    del pair_counts[p]
                if p != best:
                    s = pair_to_words.get(p)
                    if s is not None:
                        s.discard(idx)
                        if not s:
                            del pair_to_words[p]

            # слить все вхождения пары (a, b) слева направо
            new_syms: list[str] = []
            i = 0
            while i < len(syms):
                if i + 1 < len(syms) and syms[i] == a and syms[i + 1] == b:
                    new_syms.append(merged)
                    i += 2
                else:
                    new_syms.append(syms[i])
                    i += 1
            vocab[idx] = new_syms

            # добавить новые пары
            for p, c in Counter(zip(new_syms, new_syms[1:])).items():
                pair_counts[p] += c * f
                pair_to_words[p].add(idx)

        merges.append([a, b])
    return merges


def apply_merges(word: str, ranks: dict[tuple[str, str], int]) -> list[str]:
    """Применить выученные слияния к слову: жадно сливаем пару с наименьшим рангом."""
    sym = list(word) + ["</w>"]
    while len(sym) > 1:
        ranked = [(ranks[pair], i) for i, pair in enumerate(zip(sym, sym[1:])) if pair in ranks]
        if not ranked:
            break
        _, i = min(ranked)
        sym = sym[:i] + [sym[i] + sym[i + 1]] + sym[i + 2:]
    return sym


def run_bpe(corpus: str, fast: bool) -> dict:
    num_merges = 200 if fast else 1500
    min_freq = 2
    log(f"[1/4] BPE: {num_merges} слияний, порог частоты {min_freq}")

    norm = normalize_text(corpus)
    words = WORD_RE.findall(norm)
    freq = Counter(words)

    train_freq = {w: c for w, c in freq.items() if c >= min_freq}
    merges = train_bpe(train_freq, num_merges)
    ranks: dict[tuple[str, str], int] = {}
    for i, (a, b) in enumerate(merges):
        ranks.setdefault((a, b), i)

    tokens_bpe = 0
    for w, c in freq.items():
        tokens_bpe += len(apply_merges(w, ranks)) * c
    chars = sum(len(w) * c for w, c in freq.items())
    n_words = sum(freq.values())

    example_words = ["наполеон", "андрей", "сказала", "неудовольствие", "лошадь"]
    examples = {w: apply_merges(w, ranks) for w in example_words}

    result = {
        "vocab_size": len({ch for w in train_freq for ch in list(w) + ["</w>"]}) + len(merges),
        "num_merges": len(merges),
        "merges": merges,
        "stats": {
            "chars": chars,
            "words": n_words,
            "tokens_bpe": tokens_bpe,
            "tokens_per_word": round(tokens_bpe / n_words, 3),
            "compression_vs_chars": round(chars / tokens_bpe, 3),
        },
        "examples": examples,
    }
    write_json("bpe.json", result)
    log(f"  токенов/слово: {result['stats']['tokens_per_word']}, "
        f"сжатие: {result['stats']['compression_vs_chars']}")
    return result
