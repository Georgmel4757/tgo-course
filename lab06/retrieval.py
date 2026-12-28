"""Поиск по фрагментам корпуса: эмбеддинги e5 и косинусная близость."""
from __future__ import annotations

import gc

from common import ENCODER_NAME, K, log


def _batch_mean_pool(hidden, mask):
    m = mask.unsqueeze(-1).to(hidden.dtype)
    summed = (hidden * m).sum(dim=1).float()
    counts = m.sum(dim=1).clamp(min=1e-9).float()
    return summed / counts


def _normalize_rows(mat):
    import numpy as np

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return mat / norms


def embed_e5(texts: list[str], prefix: str, batch_size: int = 32):
    """Эмбеддинги e5: префикс, среднее по маске, обрезка до 512 токенов."""
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float32
    log(f"  e5 ({prefix.strip()}) на {device}, текстов: {len(texts)}")
    tokenizer = AutoTokenizer.from_pretrained(ENCODER_NAME)
    model = AutoModel.from_pretrained(ENCODER_NAME, dtype=dtype, use_kernels=False)
    model.to(device).eval()

    collected = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = [prefix + t for t in texts[start:start + batch_size]]
            enc = tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            ids = enc["input_ids"].to(device)
            mask = enc["attention_mask"].to(device)
            out = model(input_ids=ids, attention_mask=mask, return_dict=True)
            vectors = _batch_mean_pool(out.last_hidden_state, mask)
            collected.append(vectors.cpu().numpy())

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return _normalize_rows(np.concatenate(collected, axis=0).astype(np.float32))


def top_k_cosine(query_vec, matrix, k: int) -> tuple[list[int], list[float]]:
    import numpy as np

    scores = matrix @ query_vec
    order = np.argsort(-scores, kind="stable")
    top = [int(i) for i in order[:k]]
    return top, [round(float(scores[i]), 4) for i in top]


def squeeze(text: str) -> str:
    return "".join(text.split())


def run_retrieval(chunks: list[dict], questions: list[dict]) -> dict:
    log(f"[2/5] Поиск e5: фрагментов {len(chunks)}, вопросов {len(questions)}")
    passage_texts = [
        (c["heading"] + "\n" + c["text"]) if c["heading"] else c["text"]
        for c in chunks
    ]
    chunk_matrix = embed_e5(passage_texts, "passage: ")
    query_matrix = embed_e5([q["question"] for q in questions], "query: ")

    rows = []
    hits: list[bool] = []
    for qi, question in enumerate(questions):
        top, scores = top_k_cosine(query_matrix[qi], chunk_matrix, K)
        if question["answerable"] and question.get("evidence"):
            evidence = squeeze(question["evidence"])
            hit = any(evidence in squeeze(chunks[cid]["text"]) for cid in top)
        else:
            hit = None
        if hit is not None:
            hits.append(hit)
        rows.append(
            {
                "id": question["id"],
                "top": top,
                "scores": scores,
                "hit": hit,
            }
        )

    result = {
        "encoder": ENCODER_NAME,
        "k": K,
        "questions": rows,
        "hit_rate": round(sum(hits) / len(hits), 4) if hits else 0.0,
    }
    log(f"  hit_rate@{K} = {result['hit_rate']}")
    return result
