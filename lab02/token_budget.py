"""Часть 2. Токенизатор Qwen3 и бюджет контекста."""
from __future__ import annotations

from common import EN_WORD_RE, QWEN_MODEL, WORD_RE, log, normalize_text, write_json

EN_PARAGRAPH = (
    "The prince had been talking for almost an hour, and the guests were growing tired. "
    "Anna looked at the clock, then at the window, then at the clock again. "
    "Nobody dared to leave before the host, and the host did not seem to notice the time at all. "
    "A servant brought tea, and the conversation turned, as it always did in that house, "
    "to the war and to the emperor."
)

_TOKENIZER = None


def _get_qwen_tokenizer():
    global _TOKENIZER
    if _TOKENIZER is None:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(QWEN_MODEL)
    return _TOKENIZER


def count_tokens(text: str) -> int:
    """Число токенов Qwen3 в тексте (без служебных токенов)."""
    tok = _get_qwen_tokenizer()
    return len(tok(text, add_special_tokens=False)["input_ids"])


def run_tokens_per_word(corpus: str) -> dict:
    log("[2/4] Токенизатор Qwen3 и бюджет контекста")
    tok = _get_qwen_tokenizer()
    context_tokens = 4096

    words = WORD_RE.findall(normalize_text(corpus))
    ru_paragraph = " ".join(words[500:600])
    en_paragraph = EN_PARAGRAPH

    ru_ids = tok(ru_paragraph, add_special_tokens=False)["input_ids"]
    en_ids = tok(en_paragraph, add_special_tokens=False)["input_ids"]

    ru_words = len(WORD_RE.findall(ru_paragraph.lower()))
    en_words = len(EN_WORD_RE.findall(en_paragraph))

    ru_tpw = round(len(ru_ids) / ru_words, 3)
    en_tpw = round(len(en_ids) / en_words, 3)

    result = {
        "tokenizer": QWEN_MODEL,
        "vocab_size": len(tok),
        "context_tokens": context_tokens,
        "ru": {
            "words": ru_words,
            "tokens": len(ru_ids),
            "tokens_per_word": ru_tpw,
            "words_in_context": int(context_tokens / ru_tpw),
        },
        "en": {
            "words": en_words,
            "tokens": len(en_ids),
            "tokens_per_word": en_tpw,
            "words_in_context": int(context_tokens / en_tpw),
        },
        "example_ru": [tok.decode([i]) for i in ru_ids],
    }
    write_json("tokens_per_word.json", result)
    log(f"  ru: {len(ru_ids)} ток. / {ru_words} слов = {ru_tpw}; "
        f"en: {len(en_ids)} ток. / {en_words} слов = {en_tpw}")
    return result
