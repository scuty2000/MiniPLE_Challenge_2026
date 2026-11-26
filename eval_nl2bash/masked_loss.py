"""Assistant-token (masked) cross-entropy, identical in definition to SFT training.

* Sequences come ONLY from `tmpl.encode(tok, nl, bash)` (data_pipeline.chat).
* Shift exactly as the SFT loader: x = input_ids[:-1], y = labels[1:].
  The first command token is predicted from <|assistant_start|>; <|assistant_end|>
  (32763) is predicted from the last command token; prompt positions have y = -1.
* Full-vocabulary logits from the ordinary tied head (model(x)["logits"]); no
  sampled softmax, no auxiliary terms.
* `ignore_index=-1` is always passed explicitly (PyTorch's default is -100).
* Token-weighted mean over the whole split: sum of CE over positions with
  y != -1 divided by their count (not a mean of per-example means). Nats.

Padding: batches are right-padded; padded x positions hold <|bos|> and padded y
positions hold -1, so they never contribute. Attention is causal, so real
positions never see the padding to their right.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

IGNORE_INDEX = -1


def shift(enc: dict) -> tuple[list[int], list[int]]:
    ids, labels = list(enc["input_ids"]), list(enc["labels"])
    return ids[:-1], labels[1:]


def encode_rows(tmpl, tok, rows: Iterable[dict], max_len: int | None = None) -> list[dict]:
    from eval_nl2bash.common import check_encoding

    out = []
    for row in rows:
        # ChatTemplate.encode does not strip; the data pipeline strips at load
        # (data_pipeline/sources.py), so the caller must do the same here.
        enc = tmpl.encode(tok, row["nl"].strip(), row["bash"].strip())
        enc = {k: list(enc[k]) for k in ("input_ids", "labels", "loss_mask")}
        check_encoding(enc, max_len)
        out.append(enc)
    return out


def collate(examples: Sequence[dict], pad_id: int):
    """Right-pad shifted (x, y) pairs into tensors."""
    import torch

    pairs = [shift(e) for e in examples]
    width = max(len(x) for x, _ in pairs)
    x = torch.full((len(pairs), width), pad_id, dtype=torch.long)
    y = torch.full((len(pairs), width), IGNORE_INDEX, dtype=torch.long)
    for i, (xi, yi) in enumerate(pairs):
        x[i, :len(xi)] = torch.tensor(xi)
        y[i, :len(yi)] = torch.tensor(yi)
    nonpad = sum(len(xi) for xi, _ in pairs)
    return x, y, nonpad


def masked_ce_sum(logits, y):
    """(sum of CE over y != -1, number of such positions). logits: [B, T, V]."""
    import torch.nn.functional as F

    vocab = logits.size(-1)
    total = F.cross_entropy(logits.float().reshape(-1, vocab), y.reshape(-1),
                            ignore_index=IGNORE_INDEX, reduction="sum")
    return total, int((y != IGNORE_INDEX).sum())


def masked_ce_rows(logits, y):
    """Per-row (CE sum, supervised count); rows sum exactly to masked_ce_sum."""
    import torch.nn.functional as F

    b, t, vocab = logits.shape
    per_pos = F.cross_entropy(logits.float().reshape(-1, vocab), y.reshape(-1),
                              ignore_index=IGNORE_INDEX, reduction="none").view(b, t)
    return per_pos.sum(dim=1), (y != IGNORE_INDEX).sum(dim=1)


def evaluate(model, encoded: Sequence[dict], *, batch_size: int, device, dtype,
             pad_id: int) -> dict[str, Any]:
    """Token-weighted masked CE over all examples; model must be in eval mode."""
    import torch

    device = torch.device(device)
    total, count, nonpad, seq_tokens = 0.0, 0, 0, 0
    per_example: list[list[float] | None] = [None] * len(encoded)
    # Sort by length to limit padding; the result does not depend on order.
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]["input_ids"]))
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            batch = [encoded[i] for i in idx]
            x, y, n_inputs = collate(batch, pad_id)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=dtype,
                                enabled=device.type == "cuda" and dtype != torch.float32):
                logits = model(x)["logits"]
            s, c = masked_ce_sum(logits, y)
            rs, rc = masked_ce_rows(logits, y)
            for j, i in enumerate(idx):
                per_example[i] = [float(rs[j]), int(rc[j])]
            total += float(s)
            count += c
            nonpad += n_inputs
            seq_tokens += sum(len(e["input_ids"]) for e in batch)
    if count == 0:
        raise ValueError("No supervised positions")
    ce = total / count
    return {"ce": ce, "perplexity": math.exp(ce), "supervised_tokens": count,
            "nonpad_input_tokens": nonpad, "sequence_tokens": seq_tokens,
            "examples": len(encoded), "unit": "nats per supervised token",
            "per_example_ce_sum_and_count": per_example}
