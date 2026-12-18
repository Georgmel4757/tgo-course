"""Часть 3. Векторы и поиск по корпусу."""
from __future__ import annotations

import json

import numpy as np

from common import (
    ARTIFACTS,
    E5_MODEL,
    QWEN_MODEL,
    WORD_RE,
    free_memory,
    get_device_dtype,
    log,
    write_json,
)

QUERIES = [
    ("Хозяйка вечера несколько дней болела гриппом и утром разослала приглашения",
     "кашляла несколько дней"),
    ("Отец говорит, что оба его сына дураки, только один спокойный, а другой беспокойный",
     "покойный дурак"),
    ("Богатый и скупой старый князь живет в деревне, его прозвали прусским королем",
     "прозванный прусским королем"),
    ("Гости по очереди здоровались с никому не нужной тетушкой",
     "никому не интересной и не нужной тетушки"),
    ("Брат удивительно похож на сестру-красавицу, но при этом очень некрасив",
     "поразительно дурен собой"),
    ("В гостиную входит невысокий молодой князь с усталым и скучающим взглядом",
     "усталого, скучающего взгляда"),
    ("Обедневшая княгиня приехала просить, чтобы ее сына перевели в гвардию",
     "выхлопотать определение в гвардию"),
    ("Спор о революции: народ отдал Бонапарту власть, чтобы избавиться от Бурбонов",
     "избавил его от Бурбонов"),
    ("Неуклюжий толстый гость по рассеянности взял чужую генеральскую шляпу",
     "треугольную шляпу с генеральским плюмажем"),
    ("Мальчика десяти лет отправили за границу с гувернером-аббатом",
     "гувернером-аббатом за границу"),
    ("Совет другу: не женись, пока не сделал всего, что мог",
     "не женись до тех пор"),
    ("Светлая петербургская ночь, второй час, он едет домой и не может заснуть",
     "бессумрачная ночь"),
]


def split_paragraphs(corpus: str, limit: int) -> list[dict]:
    paragraphs: list[dict] = []
    for raw_line in corpus.splitlines():
        text = raw_line.strip()
        n = len(WORD_RE.findall(text.lower()))
        if 40 <= n <= 120:
            paragraphs.append({"id": len(paragraphs), "text": text})
            if len(paragraphs) >= limit:
                break
    return paragraphs


def _batch_mean_pool(hidden: "torch.Tensor", mask: "torch.Tensor") -> "torch.Tensor":
    m = mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * m).sum(dim=1).float()
    counts = m.sum(dim=1).clamp(min=1e-9).float()
    return summed / counts


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def embed_qwen(texts: list[str], mode: str, batch_size: int = 16) -> np.ndarray:
    """Средние векторы Qwen3: mode='static' — входные эмбеддинги, 'contextual' — скрытые состояния."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    device, dtype = get_device_dtype()
    log(f"  Qwen3 ({mode}) на {device}, dtype={dtype}, текстов: {len(texts)}")
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL)
    tokenizer.padding_side = "right"
    model = AutoModel.from_pretrained(QWEN_MODEL, dtype=dtype, attn_implementation="sdpa")
    model.to(device).eval()

    if mode == "static":
        emb = model.get_input_embeddings()
        collected = []
        with torch.inference_mode():
            for start in range(0, len(texts), 64):
                batch_texts = texts[start:start + 64]
                enc = tokenizer(batch_texts, return_tensors="pt", padding=True,
                                truncation=True, max_length=512, add_special_tokens=False)
                ids = enc["input_ids"].to(device)
                mask = enc["attention_mask"].to(device)
                vectors = _batch_mean_pool(emb(ids), mask)
                collected.append(vectors.cpu().numpy())
        result = np.concatenate(collected, axis=0)
    else:
        collected = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch_texts = texts[start:start + batch_size]
                enc = tokenizer(batch_texts, return_tensors="pt", padding=True,
                                truncation=True, max_length=512, add_special_tokens=False)
                ids = enc["input_ids"].to(device)
                mask = enc["attention_mask"].to(device)
                out = model(input_ids=ids, attention_mask=mask,
                            output_hidden_states=True, return_dict=True)
                hidden = out.hidden_states[-1] if out.hidden_states else out.last_hidden_state
                vectors = _batch_mean_pool(hidden, mask)
                collected.append(vectors.cpu().numpy())
        result = np.concatenate(collected, axis=0)

    free_memory(model)
    return _normalize_rows(result.astype(np.float32))


def embed_e5(texts: list[str], prefix: str, batch_size: int = 32) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    device, dtype = get_device_dtype()
    log(f"  e5 ({prefix.strip()}) на {device}, текстов: {len(texts)}")
    tokenizer = AutoTokenizer.from_pretrained(E5_MODEL)
    # e5 — маленький энкодер, на GPU считаем в float32 для точности
    model = AutoModel.from_pretrained(E5_MODEL, dtype=torch.float32 if device.type == "cuda" else dtype)
    model.to(device).eval()

    collected = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch_texts = [prefix + t for t in texts[start:start + batch_size]]
            enc = tokenizer(batch_texts, return_tensors="pt", padding=True,
                            truncation=True, max_length=512)
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            out = model(input_ids=ids, attention_mask=mask, return_dict=True)
            vectors = _batch_mean_pool(out.last_hidden_state, mask)
            collected.append(vectors.cpu().numpy())

    free_memory(model)
    return _normalize_rows(np.concatenate(collected, axis=0).astype(np.float32))


def top_k_cosine(query_vec: np.ndarray, matrix: np.ndarray, k: int) -> list[int]:
    scores = matrix @ query_vec
    order = np.argsort(-scores, kind="stable")
    return [int(i) for i in order[:k]]


def run_search(corpus: str, fast: bool) -> dict:
    limit = 60 if fast else 500
    k = 5
    log(f"[3/4] Поиск по корпусу: абзацев {limit}")

    paragraphs = split_paragraphs(corpus, limit)
    write_json("paragraphs.json", paragraphs)
    texts = [p["text"] for p in paragraphs]
    queries = [q for q, _ in QUERIES]

    # --- Qwen3: static и contextual
    qwen_embeddings = {}
    for mode in ("static", "contextual"):
        para_mat = embed_qwen(texts, mode, batch_size=16)
        query_mat = embed_qwen(queries, mode, batch_size=12)

        tops = []
        for qi in range(len(queries)):
            tops.append(top_k_cosine(query_mat[qi], para_mat, k))
        qwen_embeddings[mode] = tops

    # --- e5
    e5_para = embed_e5(texts, "passage: ")
    e5_query = embed_e5(queries, "query: ")
    e5_tops = [top_k_cosine(e5_query[qi], e5_para, k) for qi in range(len(queries))]

    tops_by_method = {
        "static": qwen_embeddings["static"],
        "contextual": qwen_embeddings["contextual"],
        "e5": e5_tops,
    }

    query_objects = []
    for qi, (query, phrase) in enumerate(QUERIES):
        hits = [p["id"] for p in paragraphs if phrase in p["text"]]
        if not hits:
            raise RuntimeError(f"не найден абзац с фразой «{phrase}»")
        answer_id = hits[0]
        query_objects.append({
            "query": query,
            "answer_phrase": phrase,
            "answer_id": answer_id,
            "top": {m: tops_by_method[m][qi] for m in ("static", "contextual", "e5")},
        })

    recall = {}
    for m in ("static", "contextual", "e5"):
        hits = sum(q["answer_id"] in q["top"][m] for q in query_objects)
        recall[m] = round(hits / len(query_objects), 3)

    result = {
        "k": k,
        "n_paragraphs": len(paragraphs),
        "queries": query_objects,
        "recall_at_k": recall,
    }
    write_json("search.json", result)
    log(f"  recall@5: {recall}")
    return result


# --------------------------------------------------------------------------- importable API

_SEARCH_CACHE: dict = {}


def search(query: str, k: int = 5, method: str = "e5") -> list[int]:
    """Top-k id абзацев для запроса (по умолчанию — поиск e5, как в части 3)."""
    if not _SEARCH_CACHE:
        paragraphs = json.loads((ARTIFACTS / "paragraphs.json").read_text(encoding="utf-8"))
        _SEARCH_CACHE["paragraphs"] = paragraphs
        _SEARCH_CACHE["texts"] = [p["text"] for p in paragraphs]
        _SEARCH_CACHE["matrices"] = {}

    def get_matrix(mode: str) -> np.ndarray:
        if mode not in _SEARCH_CACHE["matrices"]:
            if mode == "e5":
                _SEARCH_CACHE["matrices"][mode] = embed_e5(_SEARCH_CACHE["texts"], "passage: ")
            else:
                _SEARCH_CACHE["matrices"][mode] = embed_qwen(_SEARCH_CACHE["texts"], mode)
        return _SEARCH_CACHE["matrices"][mode]

    matrix = get_matrix(method)
    if method == "e5":
        qvec = embed_e5([query], "query: ")[0]
    else:
        qvec = embed_qwen([query], method)[0]
    return top_k_cosine(qvec, matrix, k)
