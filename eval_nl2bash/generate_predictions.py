"""Greedy batched generation of Bash predictions (phase 4).

    python -m eval_nl2bash.generate_predictions --checkpoint C.pt --model-kind sft \
        --test alfa --out runs/<run>/predictions.jsonl

--test alfa     the 300 ALFA tasks exactly as icalfa scores them (aa717c6), primary
--test nl2bash  feature/data's frozen NL2Bash official test (606), secondary;
                scored offline only (exact match, bash -n, bashlint template)

Decoding (identical for base and SFT): greedy (temperature 0), max_new_tokens
128, KVGenerator (BF16, FlashAttention, compiled CUDA-graph decode).

* SFT: prefix from ChatTemplate (prompting.sft_prompt_ids); stop at the first
  <|assistant_end|> (32763). prediction = decode(generated tokens before the
  stop token, special tokens kept visible).strip(); no further extraction.
* base: frozen 5-shot plain-text prompt (prompts/base_fewshot.json); stop at
  the first newline or <|bos|> in the generated text; prediction = that line
  .strip().
* no_stop: the stop condition never occurred within max_new_tokens.
* multiline: the prediction contains a newline.

KVGenerator accepts only equal-length prompts and a fixed batch size, so
prompts are grouped by token length and each chunk is padded to the batch size
by repeating its last prompt; the duplicate rows are discarded. Greedy
decoding makes rows independent, but BF16 kernels may give tiny numerical
differences with a different batch composition, so batch size is recorded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import common, data_splits, nl2sh_data, prompting

MAX_NEW_TOKENS = 128


def plan_batches(lengths: Sequence[int], batch_size: int) -> list[list[int]]:
    """Group row positions by prompt length into chunks of <= batch_size."""
    groups: dict[int, list[int]] = {}
    for pos, n in enumerate(lengths):
        groups.setdefault(n, []).append(pos)
    plan = []
    for n in sorted(groups):
        rows = groups[n]
        plan.extend(rows[i:i + batch_size] for i in range(0, len(rows), batch_size))
    return plan


def run_batches(prompts: Sequence[list[int]], batch_size: int, max_new_tokens: int | None,
                generate: Callable[[list[list[int]]], list[list[int]]]) -> list[list[int]]:
    """Return the generated ids for every prompt, padding each chunk to batch_size.

    max_new_tokens=None skips the fixed-length check (generators that stop early).
    """
    out: list[list[int] | None] = [None] * len(prompts)
    for chunk in plan_batches([len(p) for p in prompts], batch_size):
        batch = [prompts[i] for i in chunk]
        batch += [batch[-1]] * (batch_size - len(batch))
        generated = generate(batch)
        if len(generated) != batch_size or (
                max_new_tokens is not None and any(len(g) != max_new_tokens for g in generated)):
            raise RuntimeError("generator returned an unexpected shape")
        for i, pos in enumerate(chunk):
            out[pos] = list(generated[i])
    return out  # type: ignore[return-value]


def postprocess_sft(gen: list[int], tok) -> dict:
    raw = tok.decode(gen, skip_special_tokens=False)
    if common.ASSISTANT_END in gen:
        body, no_stop = gen[: gen.index(common.ASSISTANT_END)], False
    else:
        body, no_stop = gen, True
    pred = tok.decode(body, skip_special_tokens=False).strip()
    return {"prediction": pred, "raw_output": raw, "no_stop": no_stop,
            "multiline": "\n" in pred, "stop_reason": None if no_stop else "assistant_end"}


def postprocess_base(gen: list[int], tok) -> dict:
    raw = tok.decode(gen, skip_special_tokens=False)
    body, reason = gen, None
    if common.BOS in gen:
        body, reason = gen[: gen.index(common.BOS)], "bos"
    text = tok.decode(body, skip_special_tokens=False)
    if "\n" in text:
        text, reason = text.split("\n", 1)[0], "newline"
    pred = text.strip()
    return {"prediction": pred, "raw_output": raw, "no_stop": reason is None,
            "multiline": "\n" in pred, "stop_reason": reason}


def build_prompts(rows: list[dict], kind: str, tok, tmpl=None) -> tuple[list[list[int]], dict]:
    if kind == "sft":
        prompts, methods = [], set()
        for r in rows:
            ids, method = prompting.sft_prompt_ids(tmpl, tok, r["nl"])
            prompts.append(ids)
            methods.add(method)
        return prompts, {"format": "chat template prefix", "methods": sorted(methods),
                         "template": common.template_provenance()}
    doc = prompting.load_fewshot()
    return [prompting.base_prompt_ids(tok, r["nl"], doc) for r in rows], {
        "format": "plain-text 5-shot (base model has no chat tokens)",
        "fewshot_file_sha256": common.sha256_file(prompting.FEWSHOT_PATH),
        "fewshot_prompt_text_sha256": doc["prompt_text_sha256"],
        "fewshot_train_ids": [e["id"] for e in doc["examples"]]}


def make_cuda_generator(model, batch_size: int, max_new_tokens: int, compile_decode: bool,
                        cuda_graph: bool):
    import torch

    sys.path.insert(0, str(common.REPO_ROOT))
    from inference import KVGenerator

    gen = KVGenerator(model, batch_size, temperature=0.0, top_k=0, top_p=1.0,
                      compile_decode=compile_decode, cuda_graph=cuda_graph)
    gen.prepare()

    def generate(batch: list[list[int]]) -> list[list[int]]:
        inputs = torch.tensor(batch, device="cuda", dtype=torch.long)
        return gen.generate(inputs, max_new_tokens).cpu().tolist()

    return generate


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model-kind", choices=["sft", "base"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test", choices=["alfa", "nl2bash"], default="alfa")
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="feature/data processed splits (for --test nl2bash)")
    parser.add_argument("--model-name", default=None, help="label stored in each row")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--limit", type=int, help="smoke test only; never for reported numbers")
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tokenizer", type=Path, default=common.DEFAULT_TOKENIZER)
    args = parser.parse_args()
    if args.max_new_tokens != MAX_NEW_TOKENS:
        print(f"WARNING: max_new_tokens={args.max_new_tokens} differs from the protocol (128)")

    import torch

    if not torch.cuda.is_available():
        parser.error("Generation requires CUDA and FlashAttention (KVGenerator)")
    if args.test == "alfa":
        rows = nl2sh_data.load_test()
        test_info = {"test": "alfa_icalfa", "revision": nl2sh_data.DATASET_REVISION,
                     "rows_sha256": nl2sh_data.rows_sha256(rows)}
    else:
        rows = [{"index": r["index"], "id": r["id"], "nl": r["nl"], "bash": r["bash"],
                 "bash2": None, "difficulty": None}
                for r in data_splits.load_split("test_nl2bash", args.data_dir)]
        test_info = data_splits.split_info("test_nl2bash")
    rows = rows[: args.limit]
    if args.model_kind == "sft":
        tmpl, tok = common.load_template_and_tokenizer(args.tokenizer)
    else:
        from tokenizers import Tokenizer

        tmpl, tok = None, Tokenizer.from_file(str(args.tokenizer))
        common.check_special_tokens(tok)
    prompts, prompt_info = build_prompts(rows, args.model_kind, tok, tmpl)
    if max(len(p) for p in prompts) + args.max_new_tokens > 2048:
        raise SystemExit("prompt + max_new_tokens exceeds the 2048-token context")

    torch.set_float32_matmul_precision("high")
    model, info = common.load_model(args.checkpoint, "cuda", for_generation=True)
    model.to(device="cuda", dtype=torch.bfloat16).eval()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    generate = make_cuda_generator(model, args.batch_size, args.max_new_tokens,
                                   args.compile, args.cuda_graph)
    t1 = time.perf_counter()
    outputs = run_batches(prompts, args.batch_size, args.max_new_tokens, generate)
    torch.cuda.synchronize()
    t2 = time.perf_counter()

    decoding = {"strategy": "greedy", "temperature": 0, "max_new_tokens": args.max_new_tokens,
                "batch_size": args.batch_size, "dtype": "bf16", "compile": args.compile,
                "cuda_graph": args.cuda_graph,
                "stop": "<|assistant_end|>" if args.model_kind == "sft" else "newline or <|bos|>"}
    post = postprocess_sft if args.model_kind == "sft" else postprocess_base
    name = args.model_name or f"{args.model_kind}:{args.checkpoint.name}"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    counts = {"no_stop": 0, "multiline": 0, "empty": 0}
    with open(args.out, "w", encoding="utf-8") as handle:
        for row, prompt, gen in zip(rows, prompts, outputs):
            p = post(gen, tok)
            counts["no_stop"] += p["no_stop"]
            counts["multiline"] += p["multiline"]
            counts["empty"] += p["prediction"] == ""
            handle.write(json.dumps({
                "index": row["index"], "id": row.get("id"), "test": test_info.get("test", test_info.get("split")),
                "nl": row["nl"], "bash": row["bash"], "bash2": row["bash2"],
                "difficulty": row["difficulty"], "prediction": p["prediction"],
                "raw_output": p["raw_output"], "no_stop": p["no_stop"], "multiline": p["multiline"],
                "stop_reason": p["stop_reason"], "model": name,
                "checkpoint_sha256": info["checkpoint_sha256"],
                "prompt_hash": prompting.ids_hash(prompt), "decoding": decoding},
                ensure_ascii=False) + "\n")
    from eval_nl2bash.env_info import portable_argv

    meta = {"argv": portable_argv(sys.argv), "model_kind": args.model_kind, "model": name, **info,
            "n": len(rows), "limit": args.limit, "counts": counts, "decoding": decoding,
            "prompt": prompt_info, "test_set": test_info,
            "predictions_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
            "seconds_prepare": t1 - t0, "seconds_generate": t2 - t1,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("model", "n", "counts", "seconds_generate")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
