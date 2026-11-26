"""Masked assistant-token CE of one checkpoint on a frozen split.

    python -m eval_nl2bash.val_loss --checkpoint C.pt --split dev --out runs/.../dev_loss.json

Splits (feature/data files are read via data_splits, hash-checked):
  dev           NL2Bash dev from feature/data: model selection ONLY split
  alfa_icalfa   the 300 ALFA test tasks exactly as icalfa scores them (aa717c6);
                gold = `bash`. Final report only. (`test` is an alias.)
  test_alfa     feature/data's ALFA test copy (a99cb57; 5 rows differ)
  test_nl2bash  NL2Bash official test (606), secondary test, final report only
The former `val` split (splits/val_ids.json) is retired: 826 of its 1,000
pairs are inside feature/data's train_clean (LEDGER.md).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import common, data_splits, masked_loss, nl2sh_data

SPLITS = ("dev", "alfa_icalfa", "test_alfa", "test_nl2bash")


def split_rows(split: str, data_dir=None) -> tuple[list[dict], dict]:
    if split == "test":
        split = "alfa_icalfa"
    if split == "val":
        raise SystemExit("split 'val' is retired (overlaps feature/data training); use 'dev'")
    if split == "alfa_icalfa":
        rows = nl2sh_data.load_test()
        return [{"nl": r["nl"], "bash": r["bash"]} for r in rows], {
            "split": split, "dataset_revision": nl2sh_data.DATASET_REVISION,
            "test_rows_sha256": nl2sh_data.rows_sha256(rows)}
    rows = data_splits.load_split(split, data_dir)
    return [{"nl": r["nl"], "bash": r["bash"]} for r in rows], data_splits.split_info(split)


def run(checkpoint: Path, split: str, *, batch_size: int, device: str, dtype_name: str,
        tokenizer: Path, encoded_cache: dict | None = None, data_dir=None) -> dict:
    import torch

    tmpl, tok = common.load_template_and_tokenizer(tokenizer)
    if encoded_cache is not None and split in encoded_cache:
        encoded, split_info = encoded_cache[split]
    else:
        rows, split_info = split_rows(split, data_dir)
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
    return {"split": split, **result, **info, "split_info": split_info,
            "template": common.template_provenance(),
            "tokenizer_sha256": common.sha256_file(tokenizer), "batch_size": batch_size,
            "device": str(dev), "dtype": str(dtype), "torch_version": torch.__version__,
            "ignore_index": masked_loss.IGNORE_INDEX}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", choices=[*SPLITS, "test"], required=True)
    parser.add_argument("--data-dir", type=Path, default=None,
                        help="feature/data processed splits (default $MINIPLE_NL2BASH_DATA)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    parser.add_argument("--tokenizer", type=Path, default=common.DEFAULT_TOKENIZER)
    args = parser.parse_args()
    report = run(args.checkpoint, args.split, batch_size=args.batch_size, device=args.device,
                 dtype_name=args.dtype, tokenizer=args.tokenizer, data_dir=args.data_dir)
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
