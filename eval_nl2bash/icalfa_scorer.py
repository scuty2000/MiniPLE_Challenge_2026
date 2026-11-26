"""Score `predictions.jsonl` with InterCode-ALFA (icalfa 0.3.6), resumably.

* Scoring is delegated, unchanged, to `icalfa.submit_command`, one task at a
  time in a child process (`icalfa_worker.py`). Tasks run strictly
  sequentially: icalfa's container names are fixed, so two evaluations must
  never run concurrently on one Docker daemon (a lock file enforces this).
* icalfa returns 0 both for a wrong command and for a benchmark failure (it
  prints "Benchmark Error: ...", deletes all `intercode*` containers and
  returns 0). This wrapper captures icalfa's stdout and records such cases as
  `benchmark_error`, separately from wrong answers, in `errors_<mode>.jsonl`.
  A watchdog kills a task that exceeds `--task-timeout` (icalfa has no timeout
  for the gold command or the Ollama request) and records it the same way.
* Results are cached in `cache_<mode>.jsonl` keyed by (index, prediction
  sha256, mode, eval_param, icalfa version, Docker image id). Re-running the
  same command resumes; benchmark errors are retried (up to `--max-attempts`
  per invocation) and are never silently converted into wrong answers.
* At the start of every invocation the ten icalfa containers are deleted so
  that they are recreated from their images; this removes state that
  `git reset --hard; git clean -fd` cannot (anything outside the tracked tree).

Usage (from the repository root, on Linux with Docker):
    python -m eval_nl2bash.icalfa_scorer --predictions P.jsonl --mode embed --out-dir D
"""
from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval_nl2bash import env_info
from eval_nl2bash.icalfa_worker import RESULT_MARKER
from eval_nl2bash.nl2sh_data import KNOWN_REVISED_TEST_INDICES
from eval_nl2bash.stats import summarize_binary

N_TASKS = 300
IMAGES = [f"intercode-bash-{i}" for i in range(1, 6)]
DOCKERFILES = [f"nl2bash{i}.Dockerfile" for i in range(1, 6)]
CONTAINERS = [name for img in IMAGES for name in (f"{img}_ic_ctr", f"{img}_ic_ctr_eval")]
# Task counts per image, as in icalfa.main.index_to_img (checked at runtime).
IMAGE_SPLITS = [153, 49, 57, 23, 18]
MODES = {"embed": 0.75, "tfidf": None}  # default eval_param per mode
REPO_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = Path(os.environ.get("ICALFA_SCORER_LOCK", "/tmp/icalfa_scorer.lock"))

ICALFA_ERROR = "Benchmark Error:"
ICALFA_RESET = "Attempting to reset container."
ICALFA_RESET_FAILED = "Failed to reset container"


def image_index(task_index: int) -> int:
    """Image number (0-based) of a task; mirrors icalfa.main.index_to_img."""
    cumsum = 0
    for img, count in enumerate(IMAGE_SPLITS):
        if task_index < cumsum + count:
            return img
        cumsum += count
    raise ValueError(f"Task index {task_index} outside 0..{N_TASKS - 1}")


def check_index_mapping() -> None:
    from icalfa.main import index_to_img

    for i in range(N_TASKS):
        if index_to_img(i)[1] != image_index(i):
            raise RuntimeError("icalfa.main.index_to_img differs from IMAGE_SPLITS")


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


# --------------------------------------------------------------------------- I/O

def read_predictions(path: Path, allow_partial: bool) -> list[dict[str, Any]]:
    rows, seen = [], set()
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            index, pred = row.get("index"), row.get("prediction")
            if not isinstance(index, int) or not 0 <= index < N_TASKS:
                raise ValueError(f"{path}:{line_no}: bad index {index!r}")
            if not isinstance(pred, str):
                raise ValueError(f"{path}:{line_no}: prediction must be a string")
            if index in seen:
                raise ValueError(f"{path}:{line_no}: duplicate index {index}")
            seen.add(index)
            rows.append(row)
    if not allow_partial and len(seen) != N_TASKS:
        raise ValueError(f"{path}: {len(seen)} predictions, expected {N_TASKS} (use --allow-partial)")
    return sorted(rows, key=lambda r: r["index"])


def load_cache(path: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if path.exists():
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    entry = json.loads(line)
                    cache[entry["key"]] = entry  # last write wins
    return cache


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


# ------------------------------------------------------------------ execution

@dataclasses.dataclass
class WorkerOutcome:
    stdout: str
    stderr: str
    returncode: int | None
    timed_out: bool
    seconds: float


def run_worker(task: dict[str, Any], timeout: float, cwd: Path) -> WorkerOutcome:
    """Run one icalfa task in a fresh interpreter with a hard timeout."""
    start = time.monotonic()
    # `-m` with the repo root on PYTHONPATH: the package directory itself is not
    # put on sys.path, so our module names cannot shadow anything icalfa imports.
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT), env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    proc = subprocess.Popen([sys.executable, "-m", "eval_nl2bash.icalfa_worker"], cwd=cwd,
                            env=env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                            start_new_session=True)
    try:
        out, err = proc.communicate(json.dumps(task), timeout=timeout)
        return WorkerOutcome(out, err, proc.returncode, False, time.monotonic() - start)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, 9)
        out, err = proc.communicate()
        return WorkerOutcome(out or "", err or "", None, True, time.monotonic() - start)


def classify(outcome: WorkerOutcome) -> dict[str, Any]:
    """Turn raw worker output into status/score; never guesses a score."""
    result = None
    for line in outcome.stdout.splitlines():
        if line.startswith(RESULT_MARKER):
            result = json.loads(line[len(RESULT_MARKER):])
    icalfa_messages = [l for l in outcome.stdout.splitlines() if not l.startswith(RESULT_MARKER)]
    info = {"icalfa_stdout_tail": "\n".join(icalfa_messages)[-2000:],
            "stderr_tail": outcome.stderr[-2000:], "seconds": round(outcome.seconds, 3),
            "container_reset_by_icalfa": ICALFA_RESET in outcome.stdout,
            "container_reset_failed": ICALFA_RESET_FAILED in outcome.stdout}
    if outcome.timed_out:
        return {"status": "benchmark_error", "error_kind": "watchdog_timeout",
                "score": None, "icalfa_score": None, **info}
    if result is None:
        kind = "worker_crash" if outcome.returncode else "no_result"
        return {"status": "benchmark_error", "error_kind": kind, "score": None,
                "icalfa_score": None, **info}
    if ICALFA_ERROR in outcome.stdout:
        return {"status": "benchmark_error", "error_kind": "icalfa_exception", "score": None,
                "icalfa_score": int(result["score"]), **info}
    return {"status": "ok", "error_kind": None, "score": int(result["score"]),
            "icalfa_score": int(result["score"]), **info}


class DockerOps:
    """Container/image management; replaced by a fake in unit tests."""

    def recreate_containers(self) -> list[str]:
        existing = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}"],
                                  capture_output=True, text=True, check=True).stdout.split()
        removed = [name for name in CONTAINERS if name in existing]
        if removed:
            subprocess.run(["docker", "rm", "-f", *removed], capture_output=True, text=True,
                           check=True)
        return removed

    def build_images(self) -> None:
        # Same builder icalfa calls lazily inside submit_command; doing it here
        # keeps the (slow, networked) build outside the per-task watchdog.
        from icalfa.assets import bash_build_docker

        for image, dockerfile in zip(IMAGES, DOCKERFILES):
            bash_build_docker(image, dockerfile)

    def image_ids(self) -> dict[str, str | None]:
        return {img: (meta or {}).get("id")
                for img, meta in env_info.docker_info(IMAGES)["images"].items()}


# --------------------------------------------------------------------- scorer

@dataclasses.dataclass
class ScoreConfig:
    mode: str
    eval_param: float | None
    task_timeout: float = 300.0
    max_attempts: int = 2
    recreate_containers: bool = True
    # embed only: "ollama-legacy" or the truncating proxy's version string
    judge_backend: str | None = None


def cache_key(index: int, prediction: str, cfg: ScoreConfig, icalfa_version: str,
              image_id: str | None) -> str:
    fields = [index, sha256_text(prediction), cfg.mode, cfg.eval_param, icalfa_version, image_id]
    if cfg.judge_backend not in (None, "ollama-legacy"):
        fields.append(cfg.judge_backend)  # never mix results across embedding backends
    raw = json.dumps(fields)
    return sha256_text(raw)


def score_predictions(predictions: list[dict[str, Any]], cfg: ScoreConfig, out_dir: Path, *,
                      docker: DockerOps | None = None,
                      runner: Callable[[dict[str, Any], float, Path], WorkerOutcome] = run_worker,
                      icalfa_version: str = env_info.ICALFA_VERSION,
                      log: Callable[[str], None] = print) -> dict[str, Any]:
    """Score every prediction; returns the summary (also written to disk)."""
    docker = docker or DockerOps()
    out_dir.mkdir(parents=True, exist_ok=True)
    workdir = out_dir / "icalfa_cwd"
    workdir.mkdir(exist_ok=True)
    cache_path = out_dir / f"cache_{cfg.mode}.jsonl"
    errors_path = out_dir / f"errors_{cfg.mode}.jsonl"
    cache = load_cache(cache_path)

    run_meta: dict[str, Any] = {"started": now(), "config": dataclasses.asdict(cfg),
                                "icalfa_version": icalfa_version}
    docker.build_images()
    image_ids = docker.image_ids()
    run_meta["image_ids"] = image_ids
    if cfg.recreate_containers:
        run_meta["containers_removed_at_start"] = docker.recreate_containers()

    results, reused, attempted = [], 0, 0
    for row in predictions:
        index, pred = row["index"], row["prediction"]
        key = cache_key(index, pred, cfg, icalfa_version, image_ids.get(IMAGES[image_index(index)]))
        entry = cache.get(key)
        if entry is not None and entry["status"] == "ok":
            reused += 1
        else:
            prior_attempts = entry.get("attempts", 0) if entry else 0
            for attempt in range(1, cfg.max_attempts + 1):
                attempted += 1
                task = {"index": index, "command": pred, "eval_mode": cfg.mode,
                        "eval_param": cfg.eval_param}
                outcome = classify(runner(task, cfg.task_timeout, workdir))
                entry = {"key": key, "index": index, "prediction_sha256": sha256_text(pred),
                         "mode": cfg.mode, "eval_param": cfg.eval_param,
                         "icalfa_version": icalfa_version, "attempts": prior_attempts + attempt,
                         "timestamp": now(), **outcome}
                append_jsonl(cache_path, entry)
                if outcome["status"] == "ok":
                    break
                append_jsonl(errors_path, entry)
                log(f"[icalfa] index {index}: benchmark error ({outcome['error_kind']}), "
                    f"attempt {attempt}/{cfg.max_attempts}")
                # Containers may be half-reset or still running a killed command.
                docker.recreate_containers()
        results.append({k: row.get(k) for k in ("index", "difficulty", "model")} |
                       {"prediction": pred, "status": entry["status"], "score": entry["score"],
                        "icalfa_score": entry["icalfa_score"], "error_kind": entry["error_kind"],
                        "attempts": entry["attempts"]})
        if (len(results) % 25) == 0:
            log(f"[icalfa] {len(results)}/{len(predictions)} done")

    with open(out_dir / f"scores_{cfg.mode}.jsonl", "w", encoding="utf-8") as handle:
        for r in results:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = summarize(results, cfg)
    run_meta.update({"finished": now(), "reused_from_cache": reused, "attempted": attempted})
    summary["run"] = run_meta
    (out_dir / f"summary_{cfg.mode}.json").write_text(json.dumps(summary, indent=2) + "\n")
    with open(out_dir / f"runs_{cfg.mode}.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps(run_meta) + "\n")
    return summary


def summarize(results: Iterable[dict[str, Any]], cfg: ScoreConfig) -> dict[str, Any]:
    results = list(results)

    def block(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ok = [r["score"] for r in rows if r["status"] == "ok"]
        strict = [r["score"] if r["status"] == "ok" else 0 for r in rows]
        return {"n_tasks": len(rows),
                "n_benchmark_errors": sum(r["status"] != "ok" for r in rows),
                "excluding_errors": summarize_binary(ok),
                "errors_as_wrong": summarize_binary(strict)}

    by_diff: dict[str, Any] = {}
    for d in sorted({r.get("difficulty") for r in results}, key=lambda x: (x is None, x)):
        by_diff[str(d)] = block([r for r in results if r.get("difficulty") == d])
    revised = set(KNOWN_REVISED_TEST_INDICES)
    return {"mode": cfg.mode, "eval_param": cfg.eval_param,
            "judge": ("mxbai-embed-large cosine > %s (Ollama)" % cfg.eval_param
                      if cfg.mode == "embed" else "TF-IDF cosine (original InterCode)"),
            "judge_backend": cfg.judge_backend,
            "overall": block(results), "by_difficulty": by_diff,
            # Sensitivity: rows revised upstream after icalfa 0.3.6 removed.
            "excluding_revised_rows": {"excluded_indices": sorted(revised),
                                       **block([r for r in results if r["index"] not in revised])}}


# ------------------------------------------------------------------ preflight

def preflight(mode: str, allow_modified_icalfa: bool) -> dict[str, Any]:
    integrity = env_info.icalfa_integrity()
    if not integrity["matches_release_0_3_6"] and not allow_modified_icalfa:
        raise SystemExit("Installed icalfa differs from release 0.3.6: "
                         f"{integrity['mismatched_files'] + integrity['missing_files']}")
    check_index_mapping()
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        raise SystemExit("Docker daemon not reachable by this user")
    info: dict[str, Any] = {"icalfa_integrity": integrity}
    if mode == "embed":
        info["ollama"] = env_info.ollama_info()
        if not info["ollama"].get("embedding_dim"):
            raise SystemExit(f"Ollama/{env_info.EMBED_MODEL} not usable: {info['ollama']}")
        proxy = info["ollama"].get("proxy")
        info["judge_backend"] = proxy["proxy"] if proxy else "ollama-legacy"
    return info


class ScorerLock:
    """Refuse to run two icalfa evaluations at once (fixed container names)."""

    def __enter__(self):
        self.handle = open(LOCK_PATH, "w")
        try:
            fcntl.flock(self.handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another icalfa scorer holds {LOCK_PATH}; runs must be sequential")
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.handle, fcntl.LOCK_UN)
        self.handle.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--mode", choices=sorted(MODES), required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=None,
                        help="eval_param for embed mode (default 0.75)")
    parser.add_argument("--task-timeout", type=float, default=300.0)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--no-recreate-containers", action="store_true")
    parser.add_argument("--allow-modified-icalfa", action="store_true",
                        help="Proceed with a non-release icalfa (a deviation: report it)")
    args = parser.parse_args(argv)

    eval_param = MODES[args.mode] if args.threshold is None else args.threshold
    if args.mode == "tfidf" and args.threshold is not None:
        parser.error("--threshold applies only to embed mode")
    preds = read_predictions(args.predictions, args.allow_partial)
    cfg = ScoreConfig(args.mode, eval_param, args.task_timeout, args.max_attempts,
                      not args.no_recreate_containers)
    with ScorerLock():
        pre = preflight(args.mode, args.allow_modified_icalfa)
        cfg.judge_backend = pre.get("judge_backend")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        (args.out_dir / f"preflight_{args.mode}.json").write_text(
            json.dumps({"predictions": str(args.predictions),
                        "predictions_sha256": env_info.sha256_file(args.predictions),
                        "argv": env_info.portable_argv(sys.argv), **pre,
                        "environment": env_info.collect(IMAGES, with_ollama=False)},
                       indent=2, default=str) + "\n")
        summary = score_predictions(preds, cfg, args.out_dir)
    print(json.dumps({k: summary[k] for k in ("mode", "eval_param", "overall")}, indent=2))
    return 2 if summary["overall"]["n_benchmark_errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
