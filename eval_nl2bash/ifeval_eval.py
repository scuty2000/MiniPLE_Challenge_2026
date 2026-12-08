"""IFEval (verifiable instruction following) for the base and SFT checkpoints (Track E).

    python -m eval_nl2bash.ifeval_eval generate --checkpoint C.pt --model-kind sft --out R/responses.jsonl
    python -m eval_nl2bash.ifeval_eval score --responses R/responses.jsonl --out R/summary.json
    python -m eval_nl2bash.ifeval_eval score --baseline empty --out R/baseline_empty.json
    python -m eval_nl2bash.ifeval_eval compare --a R1/responses.jsonl --b R2/responses.jsonl --out cmp.json

Protocol (frozen):
  * data: `google/IFEval`, revision 966cd89545d6b6acfd7638bc708b98261ca58e84, all 541 prompts
    (834 instructions), split `train` as in lm-evaluation-harness;
  * scoring: lm-evaluation-harness `tasks/ifeval/utils.process_results` at the commit pinned in
    requirements-eval.txt; prompt-level and instruction-level accuracy, strict and loose,
    reported separately as Track E asks;
  * decoding: greedy, max_gen_toks 1280 (the harness default), one sample per prompt;
  * prompt: SFT checkpoints get the training chat template, `ChatTemplate.render_prompt(prompt)`
    (the same prefix as the NL->Bash evaluation); the base model gets the raw prompt after
    <|bos|>, zero-shot, as the harness does without a chat template;
  * response: SFT, decoded tokens before the first <|assistant_end|>; base, decoded tokens before
    the first <|bos|>. No other extraction. Both are `.strip()`ped.

The SFT arms were trained only on NL->Bash pairs, so IFEval measures how much general
instruction following survives (or appears), not the training objective. The trivial
baselines (`--baseline empty|echo`) show the floor that IFEval gives to degenerate answers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import common, prompting, stats

DATASET = "google/IFEval"
DATASET_REVISION = "966cd89545d6b6acfd7638bc708b98261ca58e84"
N_PROMPTS = 541
MAX_GEN_TOKS = 1280
CONTEXT = 2048
METRICS = ("prompt_level_strict_acc", "inst_level_strict_acc",
           "prompt_level_loose_acc", "inst_level_loose_acc")


# ------------------------------------------------------------------ data

def load_docs(limit: int | None = None) -> list[dict]:
    import datasets

    ds = datasets.load_dataset(DATASET, revision=DATASET_REVISION, split="train")
    docs = [{"key": int(r["key"]), "prompt": r["prompt"], "instruction_id_list": list(r["instruction_id_list"]),
             "kwargs": [dict(k) for k in r["kwargs"]]} for r in ds]
    if limit is None and len(docs) != N_PROMPTS:
        raise SystemExit(f"expected {N_PROMPTS} IFEval prompts, got {len(docs)}")
    return docs[:limit] if limit else docs


def docs_sha256(docs: list[dict]) -> str:
    blob = json.dumps([[d["key"], d["prompt"], d["instruction_id_list"], d["kwargs"]] for d in docs],
                      sort_keys=True, ensure_ascii=False).encode()
    return hashlib.sha256(blob).hexdigest()


# ------------------------------------------------------------------ prompts and responses

def build_prompt(kind: str, prompt: str, tok, tmpl=None) -> tuple[list[int], str]:
    if kind == "sft":
        return prompting.sft_prompt_ids(tmpl, tok, prompt)
    return [common.BOS] + tok.encode(prompt, add_special_tokens=False).ids, "bos+raw_prompt"


def extract_response(kind: str, gen: list[int], tok) -> dict:
    stop = common.ASSISTANT_END if kind == "sft" else common.BOS
    if stop in gen:
        body, no_stop = gen[: gen.index(stop)], False
    else:
        body, no_stop = gen, True
    return {"response": tok.decode(body, skip_special_tokens=False).strip(), "no_stop": no_stop,
            "n_generated_tokens": len(body)}


def generate_responses(docs: list[dict], kind: str, tok, tmpl, generate: Callable[[list[list[int]]], list[list[int]]],
                       *, batch_size: int, fixed_len: int | None, max_new_tokens: int) -> list[dict]:
    from eval_nl2bash import generate_predictions as gp

    prompts, methods = zip(*(build_prompt(kind, d["prompt"], tok, tmpl) for d in docs)) if docs else ((), ())
    longest = max((len(p) for p in prompts), default=0)
    if longest + max_new_tokens > CONTEXT:
        raise SystemExit(f"prompt ({longest}) + max_new_tokens ({max_new_tokens}) exceeds {CONTEXT}")
    outputs = gp.run_batches(list(prompts), batch_size, fixed_len, generate)
    rows = []
    for d, ids, method, gen in zip(docs, prompts, methods, outputs):
        rows.append({"key": d["key"], "prompt": d["prompt"], **extract_response(kind, gen, tok),
                     "prompt_method": method, "prompt_hash": prompting.ids_hash(ids)})
    return rows


# ------------------------------------------------------------------ scoring

def score_rows(docs: list[dict], responses: dict[int, str]) -> list[dict]:
    """Score with the harness's process_results, made deterministic.

    The harness is not deterministic on its own. `langdetect`, used by the language and case
    instructions, is random unless DetectorFactory.seed is set. Some instruction builders also
    draw a random parameter when the document's value is invalid; letter_frequency does this
    for a non-ASCII letter. Both RNGs are therefore seeded: langdetect once, and Python's
    `random` per document from its key. The checking rules are unchanged (LEDGER entry 98).
    """
    import random

    import langdetect
    from lm_eval.tasks.ifeval import utils as ifeval_utils

    langdetect.DetectorFactory.seed = 0
    out = []
    for d in docs:
        random.seed(d["key"])
        r = ifeval_utils.process_results(d, [responses[d["key"]]])
        out.append({"key": d["key"], "instruction_id_list": d["instruction_id_list"], **r})
    return out


def summarize(scored: list[dict]) -> dict:
    res: dict = {"n_prompts": len(scored), "n_instructions": sum(len(s["instruction_id_list"]) for s in scored)}
    for level in ("strict", "loose"):
        prompt = [int(s[f"prompt_level_{level}_acc"]) for s in scored]
        res[f"prompt_level_{level}"] = stats.summarize_binary(prompt)
        pairs = [(float(sum(s[f"inst_level_{level}_acc"])), float(len(s[f"inst_level_{level}_acc"]))) for s in scored]
        followed, total = sum(a for a, _ in pairs), sum(b for _, b in pairs)
        lo, hi = stats.bootstrap_ratio_ci(pairs)  # clustered by prompt
        res[f"inst_level_{level}"] = {"n": int(total), "correct": int(followed),
                                      "accuracy": followed / total if total else None, "ci95": [lo, hi]}
    cats: dict[str, list[int]] = {}
    for s in scored:
        for iid, ok in zip(s["instruction_id_list"], s["inst_level_strict_acc"]):
            cats.setdefault(iid.split(":")[0], []).append(int(ok))
    res["inst_level_strict_by_category"] = {c: {"n": len(v), "correct": sum(v)} for c, v in sorted(cats.items())}
    return res


def compare(a: list[dict], b: list[dict]) -> dict:
    by_b = {s["key"]: s for s in b}
    if sorted(by_b) != sorted(s["key"] for s in a):
        raise SystemExit("the two score files cover different prompts")
    out = {}
    for level in ("strict", "loose"):
        k = f"prompt_level_{level}_acc"
        a_only = sum(bool(s[k]) and not by_b[s["key"]][k] for s in a)
        b_only = sum(not s[k] and bool(by_b[s["key"]][k]) for s in a)
        out[f"prompt_level_{level}"] = {"a_correct": sum(bool(s[k]) for s in a), "b_correct": sum(bool(s[k]) for s in b),
                                        "a_only": a_only, "b_only": b_only, "p": stats.mcnemar_exact(a_only, b_only)}
        ki = f"inst_level_{level}_acc"
        diffs = [float(sum(s[ki]) - sum(by_b[s["key"]][ki])) for s in a]
        n_inst = sum(len(s[ki]) for s in a)
        pairs = [(d, float(len(s[ki]))) for d, s in zip(diffs, a)]
        lo, hi = stats.bootstrap_ratio_ci(pairs)
        out[f"inst_level_{level}_diff"] = {"estimate": sum(diffs) / n_inst, "ci95": [lo, hi]}
    return out


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def responses_from_file(path: Path) -> dict[int, str]:
    rows = read_jsonl(path)
    resp = {int(r["key"]): r["response"] for r in rows}
    if len(resp) != len(rows):
        raise SystemExit(f"duplicate keys in {path}")
    return resp


# ------------------------------------------------------------------ CLI

def cmd_generate(args) -> int:
    import torch

    from eval_nl2bash import chat_infer
    from eval_nl2bash import generate_predictions as gp
    from eval_nl2bash.env_info import portable_argv

    device = chat_infer.choose_device(args.device)
    if device.type != "cuda" and args.limit is None:
        raise SystemExit("reported IFEval numbers need CUDA (KVGenerator, BF16); use --limit for a CPU/MPS smoke test")
    docs = load_docs(args.limit)
    state_format = common.read_checkpoint(args.checkpoint).get("format")
    if (args.model_kind == "sft") != (state_format == common.SFT_CHECKPOINT_FORMAT):
        raise SystemExit(f"--model-kind {args.model_kind} does not match checkpoint format {state_format!r}")
    if args.model_kind == "sft":
        tmpl, tok = common.load_template_and_tokenizer(args.tokenizer)
    else:
        from tokenizers import Tokenizer

        tmpl, tok = None, Tokenizer.from_file(str(args.tokenizer))
        common.check_special_tokens(tok)
    on_cuda = device.type == "cuda"
    if on_cuda:
        torch.set_float32_matmul_precision("high")
    model, info = common.load_model(args.checkpoint, device, for_generation=on_cuda)
    model.to(device=device, dtype=torch.bfloat16 if on_cuda else torch.float32).eval()
    if on_cuda:
        generate = gp.make_cuda_generator(model, args.batch_size, args.max_new_tokens, args.compile, args.cuda_graph)
        backend, fixed = "cuda-kvgenerator-bf16", args.max_new_tokens
    else:
        stop = common.ASSISTANT_END if args.model_kind == "sft" else common.BOS

        def generate(batch):
            return [chat_infer.greedy_no_cache(model, p, args.max_new_tokens, stop, device) for p in batch]

        backend, fixed = f"{device.type}-nocache-fp32", None
    t0 = time.perf_counter()
    rows = generate_responses(docs, args.model_kind, tok, tmpl, generate, batch_size=args.batch_size,
                              fixed_len=fixed, max_new_tokens=args.max_new_tokens)
    seconds = time.perf_counter() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as h:
        for r in rows:
            h.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta = {"argv": portable_argv(sys.argv), "model_kind": args.model_kind, **info, "backend": backend,
            "dataset": DATASET, "dataset_revision": DATASET_REVISION, "n": len(rows), "limit": args.limit,
            "docs_sha256": docs_sha256(docs),
            "decoding": {"strategy": "greedy", "temperature": 0, "max_new_tokens": args.max_new_tokens,
                         "batch_size": args.batch_size,
                         "stop": "<|assistant_end|>" if args.model_kind == "sft" else "<|bos|>",
                         "compile": on_cuda and args.compile, "cuda_graph": on_cuda and args.cuda_graph},
            "prompt_methods": sorted({r["prompt_method"] for r in rows}),
            "counts": {"no_stop": sum(r["no_stop"] for r in rows), "empty": sum(r["response"] == "" for r in rows)},
            "responses_sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(), "seconds_generate": seconds}
    if on_cuda:
        meta.update({"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__})
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({k: meta[k] for k in ("model_kind", "n", "counts", "seconds_generate")}, indent=1))
    return 0


def cmd_score(args) -> int:
    docs = load_docs(args.limit)
    if args.baseline:
        responses = {d["key"]: ("" if args.baseline == "empty" else d["prompt"]) for d in docs}
        source = f"baseline:{args.baseline}"
    else:
        responses = responses_from_file(args.responses)
        missing = [d["key"] for d in docs if d["key"] not in responses]
        if missing:
            raise SystemExit(f"{len(missing)} prompts have no response (first: {missing[:5]})")
        source = str(args.responses.name)
    scored = score_rows(docs, responses)
    summary = {"source": source, "dataset_revision": DATASET_REVISION, "docs_sha256": docs_sha256(docs),
               "limit": args.limit, **summarize(scored)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2) + "\n")
    args.out.with_name(args.out.stem + "_rows.jsonl").write_text(
        "".join(json.dumps(s) + "\n" for s in scored))
    print(json.dumps({k: summary[k]["accuracy"] for k in summary if k.startswith(("prompt_level", "inst_level_s", "inst_level_l"))
                      and isinstance(summary[k], dict) and "accuracy" in summary[k]}, indent=1))
    return 0


def cmd_compare(args) -> int:
    docs = load_docs(args.limit)
    a = score_rows(docs, responses_from_file(args.a))
    b = score_rows(docs, responses_from_file(args.b))
    res = {"a": str(args.a), "b": str(args.b), **compare(a, b)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--checkpoint", type=Path, required=True)
    g.add_argument("--model-kind", choices=["sft", "base"], required=True)
    g.add_argument("--out", type=Path, required=True)
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--max-new-tokens", type=int, default=MAX_GEN_TOKS)
    g.add_argument("--device", default="auto")
    g.add_argument("--limit", type=int, help="smoke test only; never for reported numbers")
    g.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--tokenizer", type=Path, default=common.DEFAULT_TOKENIZER)
    s = sub.add_parser("score")
    src = s.add_mutually_exclusive_group(required=True)
    src.add_argument("--responses", type=Path)
    src.add_argument("--baseline", choices=["empty", "echo"])
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--limit", type=int)
    c = sub.add_parser("compare")
    c.add_argument("--a", type=Path, required=True)
    c.add_argument("--b", type=Path, required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--limit", type=int)
    args = p.parse_args(argv)
    if getattr(args, "max_new_tokens", MAX_GEN_TOKS) != MAX_GEN_TOKS:
        print(f"WARNING: max_new_tokens={args.max_new_tokens} differs from the protocol ({MAX_GEN_TOKS})")
    return {"generate": cmd_generate, "score": cmd_score, "compare": cmd_compare}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
