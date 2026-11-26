"""Masked assistant-token CE of one checkpoint on the frozen val or test split.

    python -m eval_nl2bash.val_loss --checkpoint C.pt --split val --out runs/.../val_loss.json

`val`  = the 1,000 frozen pairs in splits/val_ids.json (model selection).
`test` = the 300 test pairs (nl + gold `bash`), for the final report only.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import common, masked_loss, nl2sh_data

SPLITS_DIR = Path(__file__).resolve().parent / "splits"


def split_rows(split: str) -> tuple[list[dict], dict]:
    if split == "test":
        rows = nl2sh_data.load_test()
        return [{"nl": r["nl"], "bash": r["bash"]} for r in rows], {
            "test_rows_sha256": nl2sh_data.rows_sha256(rows)}
    val_doc = json.loads((SPLITS_DIR / "val_ids.json").read_text())
    if val_doc["revision"] != nl2sh_data.DATASET_REVISION:
        raise ValueError("val_ids.json was built for a different dataset revision")
    train = nl2sh_data.load_train()
    rows = [train[i] for i in val_doc["ids"]]
    if nl2sh_data.rows_sha256(rows) != val_doc["rows_sha256"]:
        raise ValueError("Validation rows do not match val_ids.json rows_sha256")
    return rows, {"val_ids_sha256": common.sha256_file(SPLITS_DIR / "val_ids.json"),
                  "val_rows_sha256": val_doc["rows_sha256"]}


def run(checkpoint: Path, split: str, *, batch_size: int, device: str, dtype_name: str,
        tokenizer: Path, encoded_cache: dict | None = None, model_cache=None) -> dict:
    import torch

    tmpl, tok = common.load_template_and_tokenizer(tokenizer)
    if encoded_cache is not None and split in encoded_cache:
        encoded, split_info = encoded_cache[split]
    else:
        rows, split_info = split_rows(split)
        encoded = masked_loss.encode_rows(tmpl, tok, rows, max_len=2048)
        if encoded_cache is not None:
            encoded_cache[split] = (encoded, split_info)
    dev = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = {"bf16": torch.bfloat16, "fp32": torch.float32}[
        dtype_name if dtype_name != "auto" else ("bf16" if dev.type == "cuda" else "fp32")]
    model, info = common.load_model(checkpoint, dev)
    model.to(dev)
    result = masked_loss.evaluate(model, encoded, batch_size=batch_size, device=dev,
                                  dtype=dtype, pad_id=common.BOS)
    del model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {"split": split, **result, **info, "dataset_revision": nl2sh_data.DATASET_REVISION,
            **split_info, "template": common.template_provenance(),
            "tokenizer_sha256": common.sha256_file(tokenizer), "batch_size": batch_size,
            "device": str(dev), "dtype": str(dtype), "torch_version": torch.__version__,
            "ignore_index": masked_loss.IGNORE_INDEX}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    parser.add_argument("--tokenizer", type=Path, default=common.DEFAULT_TOKENIZER)
    args = parser.parse_args()
    report = run(args.checkpoint, args.split, batch_size=args.batch_size, device=args.device,
                 dtype_name=args.dtype, tokenizer=args.tokenizer)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
