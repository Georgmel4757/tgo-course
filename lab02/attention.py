"""Часть 4. Внимание: карта местоимения и размывание инструкции."""
from __future__ import annotations

import csv
import re

from common import ARTIFACTS, QWEN_MODEL, free_memory, get_device_dtype, log, normalize_text, write_json

ATTENTION_SENTENCE = "Врач осмотрел пациента и сказал, что его анализы готовы."
PRONOUN = "его"
ANTECEDENT = "пациента"
INSTRUCTION = "Отвечай только по-русски и в конце каждого ответа ставь слово КОНЕЦ."


def _dispatch_attention():
    import torch
    from transformers import AutoModel

    device, dtype = get_device_dtype()
    log(f"  Qwen3 eager на {device}, dtype={dtype}")
    model = AutoModel.from_pretrained(
        QWEN_MODEL, dtype=dtype, attn_implementation="eager"
    )
    model.to(device).eval()
    return model, device


def run_attention_map() -> dict:
    import torch
    from transformers import AutoTokenizer

    log("[4/4] Внимание: карта местоимения и размывание инструкции")
    toc = AutoTokenizer.from_pretrained(QWEN_MODEL)
    model, device = _dispatch_attention()

    enc = toc(
        ATTENTION_SENTENCE,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    ids = enc["input_ids"]
    offsets = enc["offset_mapping"]
    tokens = [toc.decode([i]) for i in ids]

    lower = ATTENTION_SENTENCE.lower()
    pron_span = re.search(r"\b" + re.escape(PRONOUN) + r"\b", lower).span()
    ante_span = re.search(r"\b" + re.escape(ANTECEDENT) + r"\b", lower).span()

    def token_positions(span):
        start, end = span
        return [i for i, (s, e) in enumerate(offsets) if e > start and s < end]

    pronoun_pos = token_positions(pron_span)
    antecedent_pos = token_positions(ante_span)
    last_pronoun = max(pronoun_pos)

    log(f"  tokens={tokens}")
    log(f"  pronoun_pos={pronoun_pos}, antecedent_pos={antecedent_pos}")

    with torch.inference_mode():
        input_ids = torch.tensor([ids], device=device)
        out = model(input_ids=input_ids, output_attentions=True, return_dict=True)
    attentions = out.attentions  # list of [1, heads, seq, seq]

    best = (-1.0, 0, 0)
    for layer, att in enumerate(attentions):
        rows = att[0, :, last_pronoun, :]  # [heads, seq]
        shares = rows[:, antecedent_pos].sum(dim=-1).float()
        head = int(torch.argmax(shares).item())
        value = float(shares[head].item())
        if value > best[0]:
            best = (value, layer, head)

    _, best_layer, best_head = best
    weights = attentions[best_layer][0, best_head, last_pronoun, :].float().cpu()
    weights = weights / weights.sum()
    weights = [float(x) for x in weights.tolist()]
    share = round(sum(weights[i] for i in antecedent_pos), 4)

    result = {
        "sentence": ATTENTION_SENTENCE,
        "tokens": tokens,
        "pronoun_pos": pronoun_pos,
        "antecedent_pos": antecedent_pos,
        "best_layer": best_layer,
        "best_head": best_head,
        "weights": weights,
        "share_on_antecedent": share,
    }
    write_json("attention_map.json", result)
    log(f"  лучшая голова: слой {best_layer}, голова {best_head}, доля {share}")

    # картинка
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = ["#d62728" if i in antecedent_pos else "#4c72b0" for i in range(len(tokens))]
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(range(len(tokens)), weights, color=colors)
    ax.set_xticks(range(len(tokens)))
    ax.set_xticklabels(tokens, rotation=45, ha="right")
    ax.set_ylabel("Вес внимания")
    ax.set_title(
        f"Внимание от «{PRONOUN}» (позиция {last_pronoun}) — слой {best_layer}, голова {best_head}; "
        f"доля на «{ANTECEDENT}» = {share:.3f}"
    )
    fig.tight_layout()
    fig.savefig(ARTIFACTS / "attention_map.png", dpi=150)
    plt.close(fig)
    log("  записан attention_map.png")
    return result


def run_dilution(corpus: str, fast: bool) -> list[dict]:
    import torch
    from transformers import AutoTokenizer

    lengths = [64, 256, 768] if fast else [128, 512, 1024]
    toc = AutoTokenizer.from_pretrained(QWEN_MODEL)
    model, device = _dispatch_attention()

    instr_text = INSTRUCTION + "\n"
    instr_ids = toc(instr_text, add_special_tokens=False)["input_ids"]
    instruction_len = len(instr_ids) - 1  # без первого токена (attention sink)

    # запас текста корпуса, чтобы хватило на самый длинный контекст;
    # корпус приводим к нижнему регистру и заменяем «ё» на «е», как в части 1
    norm_corpus = normalize_text(corpus)
    corpus_ids = toc(norm_corpus[:60000], add_special_tokens=False)["input_ids"]
    if len(corpus_ids) < max(lengths):
        corpus_ids = toc(norm_corpus[:300000], add_special_tokens=False)["input_ids"]

    rows = []
    for ctx in lengths:
        need = ctx - len(instr_ids)
        ids = instr_ids + corpus_ids[:need]
        assert len(ids) == ctx, f"длина входа {len(ids)} != {ctx}"

        with torch.inference_mode():
            input_ids = torch.tensor([ids], device=device)
            out = model(input_ids=input_ids, output_attentions=True, return_dict=True)
        atts = out.attentions
        last_rows = torch.stack([att[0, :, -1, :].float().mean(dim=0) for att in atts], dim=0)
        avg_weights = last_rows.mean(dim=0)  # [ctx]
        share_instruction = float(avg_weights[1:len(instr_ids)].sum().item())
        sink_share = float(avg_weights[0].item())
        uniform_share = instruction_len / ctx

        rows.append({
            "context_len": ctx,
            "instruction_len": instruction_len,
            "share_on_instruction": round(share_instruction, 5),
            "sink_share": round(sink_share, 5),
            "uniform_share": round(uniform_share, 5),
        })
        log(f"  len={ctx}: инструкция={share_instruction:.5f}, "
            f"sink={sink_share:.5f}, равномерно={uniform_share:.5f}")
        del out, atts, last_rows, avg_weights
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    free_memory(model)

    path = ARTIFACTS / "dilution.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["context_len", "instruction_len", "share_on_instruction",
                        "sink_share", "uniform_share"],
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    log("  записан dilution.csv")
    return rows
