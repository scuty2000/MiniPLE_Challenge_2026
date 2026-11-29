"""Reproducible single-turn chat inference for an SFT checkpoint (Track E).

    python -m eval_nl2bash.chat_infer --checkpoint runs/sft_curated_full/best_dev.pt \
        --nl "list all files in the current directory"
    python -m eval_nl2bash.chat_infer --checkpoint C.pt --file requests.txt --out answers.jsonl
    python -m eval_nl2bash.chat_infer --checkpoint C.pt --interactive

The generated command is only printed, never executed.

Prompt, decoding and post-processing are exactly those of
`generate_predictions.py --model-kind sft`:
  * prefix from `ChatTemplate.render_prompt(nl)`, cross-checked against
    `encode(nl, "x")` truncated after <|assistant_start|> (prompting.sft_prompt_ids);
  * greedy decoding, max_new_tokens 128;
  * stop at the first <|assistant_end|>; prediction = decoded tokens before
    the stop token, `.strip()`, with no further extraction.

Backends (`--device auto` picks cuda, then mps, then cpu):
  cuda      KVGenerator (BF16, FlashAttention, KV cache, optional compile/CUDA
            graph): the evaluation path. For the same request, checkpoint and
            batch size it reproduces generate_predictions.
  cpu, mps  portable greedy loop without KV cache (full forward per new token,
            SDPA attention, FP32), stopping at <|assistant_end|>. For demos on
            machines without CUDA; FP32 vs BF16 numerics can change a greedy
            choice in rare cases, so never use it for reported numbers.

One JSON object per request is written to --out (or printed with --json):
  {nl, prediction, raw_output, no_stop, multiline, stop_reason,
   n_generated_tokens, checkpoint_sha256, prompt_hash, prompt_method,
   decoding, backend}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Callable, Iterable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import common, prompting
from eval_nl2bash import generate_predictions as gp

MAX_NEW_TOKENS = gp.MAX_NEW_TOKENS


def choose_device(spec: str):
    import torch

    if spec != "auto":
        return torch.device(spec)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def greedy_no_cache(model, prompt: list[int], max_new_tokens: int, stop_id: int, device) -> list[int]:
    """Portable greedy decoding: recompute the full sequence for every new token."""
    import torch

    ids, out = list(prompt), []
    with torch.inference_mode():
        for _ in range(max_new_tokens):
            x = torch.tensor([ids], dtype=torch.long, device=device)
            logits = model(x)["logits"][0, -1]
            nxt = int(torch.argmax(logits.float()))
            out.append(nxt)
            ids.append(nxt)
            if nxt == stop_id:
                break
    return out


def make_generator(model, device, *, batch_size: int, max_new_tokens: int, compile_decode: bool,
                   cuda_graph: bool) -> tuple[Callable[[list[list[int]]], list[list[int]]], str]:
    """Return (generate(batch) -> generated ids per prompt, backend name)."""
    if device.type == "cuda":
        gen = gp.make_cuda_generator(model, batch_size, max_new_tokens, compile_decode, cuda_graph)
        return gen, "cuda-kvgenerator-bf16"

    def generate(batch: list[list[int]]) -> list[list[int]]:
        return [greedy_no_cache(model, p, max_new_tokens, common.ASSISTANT_END, device) for p in batch]

    return generate, f"{device.type}-nocache-fp32"


class ChatModel:
    """Load once, answer many requests with the evaluation's SFT prompt and decoding."""

    def __init__(self, checkpoint: Path, *, device: str = "auto", batch_size: int = 1,
                 max_new_tokens: int = MAX_NEW_TOKENS, compile_decode: bool = True,
                 cuda_graph: bool = True, allow_non_sft: bool = False,
                 tokenizer: Path = common.DEFAULT_TOKENIZER):
        import torch

        state_format = common.read_checkpoint(checkpoint).get("format")
        if state_format != common.SFT_CHECKPOINT_FORMAT and not allow_non_sft:
            raise SystemExit(f"{checkpoint} is not an SFT checkpoint ({state_format!r}); the base model "
                             "was not trained on the chat template. Pass --allow-non-sft to try anyway.")
        self.tmpl, self.tok = common.load_template_and_tokenizer(tokenizer)
        self.device = choose_device(device)
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        on_cuda = self.device.type == "cuda"
        if on_cuda:
            torch.set_float32_matmul_precision("high")
        model, self.info = common.load_model(checkpoint, self.device, for_generation=on_cuda)
        model.to(device=self.device, dtype=torch.bfloat16 if on_cuda else torch.float32).eval()
        self.model = model
        self.generate, self.backend = make_generator(model, self.device, batch_size=batch_size,
                                                     max_new_tokens=max_new_tokens,
                                                     compile_decode=compile_decode, cuda_graph=cuda_graph)
        self.decoding = {"strategy": "greedy", "temperature": 0, "max_new_tokens": max_new_tokens,
                         "batch_size": batch_size, "stop": "<|assistant_end|>",
                         "dtype": "bf16" if on_cuda else "fp32", "compile": on_cuda and compile_decode,
                         "cuda_graph": on_cuda and cuda_graph}

    def answer(self, requests: Iterable[str]) -> list[dict]:
        requests = [r for r in (q.strip() for q in requests) if r]
        prompts, methods = [], []
        for nl in requests:
            ids, method = prompting.sft_prompt_ids(self.tmpl, self.tok, nl)
            if len(ids) + self.max_new_tokens > 2048:
                raise SystemExit(f"request too long for the 2048-token context: {nl[:60]!r}")
            prompts.append(ids)
            methods.append(method)
        fixed = self.max_new_tokens if self.device.type == "cuda" else None  # KVGenerator never stops early
        outputs = gp.run_batches(prompts, self.batch_size, fixed, self.generate) if prompts else []
        rows = []
        for nl, ids, method, gen in zip(requests, prompts, methods, outputs):
            post = gp.postprocess_sft(gen, self.tok)
            rows.append({"nl": nl, **post, "n_generated_tokens": len(gen),
                         "checkpoint_sha256": self.info["checkpoint_sha256"],
                         "prompt_hash": prompting.ids_hash(ids), "prompt_method": method,
                         "decoding": self.decoding, "backend": self.backend})
        return rows


def read_requests(args) -> list[str]:
    requests = list(args.nl or [])
    if args.file:
        requests += [l for l in Path(args.file).read_text(encoding="utf-8").splitlines() if l.strip()]
    return requests


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--nl", action="append", help="request; repeat for several")
    parser.add_argument("--file", type=Path, help="one request per line")
    parser.add_argument("--interactive", action="store_true", help="read requests from stdin")
    parser.add_argument("--out", type=Path, help="write JSONL here")
    parser.add_argument("--json", action="store_true", help="print full JSON per request")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    parser.add_argument("--batch-size", type=int, default=1,
                        help="CUDA only; use 32 to mirror generate_predictions exactly")
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--cuda-graph", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--allow-non-sft", action="store_true")
    parser.add_argument("--tokenizer", type=Path, default=common.DEFAULT_TOKENIZER)
    args = parser.parse_args(argv)
    if not (args.nl or args.file or args.interactive):
        parser.error("give --nl, --file or --interactive")
    if args.max_new_tokens != MAX_NEW_TOKENS:
        print(f"WARNING: max_new_tokens={args.max_new_tokens} differs from the protocol (128)",
              file=sys.stderr)
    chat = ChatModel(args.checkpoint, device=args.device, batch_size=args.batch_size,
                     max_new_tokens=args.max_new_tokens, compile_decode=args.compile,
                     cuda_graph=args.cuda_graph, allow_non_sft=args.allow_non_sft,
                     tokenizer=args.tokenizer)
    print(f"[chat_infer] backend={chat.backend} checkpoint_sha256={chat.info['checkpoint_sha256'][:12]}…",
          file=sys.stderr)
    out = open(args.out, "w", encoding="utf-8") if args.out else None

    def emit(rows: list[dict]) -> None:
        for r in rows:
            if out:
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                out.flush()
            if args.json:
                print(json.dumps(r, ensure_ascii=False, indent=2))
            else:
                flag = "  [no stop token]" if r["no_stop"] else ""
                print(f"{r['nl']}\n  -> {r['prediction']}{flag}")

    try:
        batch = read_requests(args)
        if batch:
            t0 = time.perf_counter()
            emit(chat.answer(batch))
            print(f"[chat_infer] {len(batch)} request(s) in {time.perf_counter() - t0:.1f}s", file=sys.stderr)
        if args.interactive:
            print("Type a request (empty line or Ctrl-D to quit).", file=sys.stderr)
            for line in sys.stdin:
                if not line.strip():
                    break
                emit(chat.answer([line]))
    finally:
        if out:
            out.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
