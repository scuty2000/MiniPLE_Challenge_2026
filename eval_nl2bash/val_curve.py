"""Validation-loss curve over a directory of SFT checkpoints (for checkpoint choice).

    python -m eval_nl2bash.val_curve --checkpoint-dir runs/sft_x --out-dir runs/sft_x/val_curve

Every `*.pt` under the directory is scored on the frozen VALIDATION split only
(never test), one at a time, and appended to `val_curve.jsonl` keyed by the
checkpoint sha256, so re-running only scores new checkpoints. Writes
`val_curve.png` (CE vs training step) and reports the minimum. Choosing the
checkpoint remains a human decision recorded in the ledger.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import common, val_loss


def load_done(path: Path) -> dict[str, dict]:
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["checkpoint_sha256"]] = row
    return done


def plot(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [r for r in rows if r.get("step") is not None]
    if not rows:
        return
    rows.sort(key=lambda r: r["step"])
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot([r["step"] for r in rows], [r["ce"] for r in rows], marker="o")
    best = min(rows, key=lambda r: r["ce"])
    ax.scatter([best["step"]], [best["ce"]], color="black", zorder=3,
               label=f"min {best['ce']:.4f} @ step {best['step']}")
    ax.set_xlabel("checkpoint 'step' field, as saved by the SFT trainer")
    ax.set_ylabel("validation masked CE (nats/token)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--glob", default="**/*.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp32"], default="auto")
    parser.add_argument("--tokenizer", type=Path, default=common.DEFAULT_TOKENIZER)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = args.out_dir / "val_curve.jsonl"
    done = load_done(curve_path)
    cache: dict = {}
    for ckpt in sorted(args.checkpoint_dir.glob(args.glob)):
        if ckpt.name.endswith(".tmp"):
            continue
        sha = common.sha256_file(ckpt)
        if sha in done:
            print(f"skip {ckpt} (already scored)")
            continue
        row = val_loss.run(ckpt, "val", batch_size=args.batch_size, device=args.device,
                           dtype_name=args.dtype, tokenizer=args.tokenizer, encoded_cache=cache)
        done[sha] = row
        with open(curve_path, "a") as handle:
            handle.write(json.dumps(row) + "\n")
        print(f"{ckpt}: step={row['step']} val CE={row['ce']:.5f}")
    rows = list(done.values())
    plot(rows, args.out_dir / "val_curve.png")
    if rows:
        best = min(rows, key=lambda r: r["ce"])
        summary = {"n_checkpoints": len(rows), "best": {k: best[k] for k in
                   ("checkpoint", "checkpoint_sha256", "step", "ce", "perplexity")},
                   "note": "selection uses validation only"}
        (args.out_dir / "val_curve_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
