# Evaluation ledger (track E, branch feature/eval)

This file records every evaluation attempt, failed ones included. Times are given only when
they were measured.

## 2026-11-26: phase 1, benchmark setup (code written on macOS, runs go on the Linux host)

| # | What | Command | Where | Result |
|---|---|---|---|---|
| 1 | Read icalfa 0.3.6 source | `pip download icalfa==0.3.6` (sdist + wheel) | macOS (scratch) | Wheel sha256 `621590a4…7eeb`, sdist `c81162af…3730`; the wheel and sdist files are byte-identical. Per-file hashes are in `env_info.py` |
| 2 | Pin the dataset revision | `HfApi().dataset_info` | macOS | Latest commit is `a99cb578…6ba` ("Citation update", 2026-02-28). History: `6cbd6af5` "Fixes from 0penEye" (2026-02-28); the previous data commit is `aa717c64…716` (2025-04-06) |
| 3 | Alignment check, HF latest vs icalfa | `python -m eval_nl2bash.check_alignment --out …/alignment.json` | macOS, icalfa from the verified wheel | **NOT ALIGNED**: `nl`=`query` on 297/300 rows (150, 190, 284 differ); `bash`=`gold` on 298/300 (38, 100 differ); best shift = 0. See `results/phase1/alignment_a99cb57.json` |
| 4 | Alignment check, HF `aa717c64` vs icalfa | same, with `--revision aa717c64…` | macOS | **ALIGNED**: nl, bash, bash2 and difficulty match on 300/300 rows. See `results/phase1/alignment_aa717c6.json` |
| 5 | What "Fixes from 0penEye" changed | row-wise diff of the two revisions | macOS | Test rows 38, 100, 150, 190, 284 changed (details below). Train: 40,639 rows in both revisions, 0 rows changed |
| 6 | Scorer unit tests | `python -m unittest eval_nl2bash.tests.test_icalfa_scorer` | macOS, Python 3.11.4, CPU | 14/14 pass (fake icalfa; no Docker) |

The test rows changed after icalfa 0.3.6. icalfa still scores with the old `gold`.

- **38:** `bash` went from `echo 'hello' | base64` to `echo -n 'hello' | base64`. The `nl` is
  unchanged.
- **100:** `bash` went from `awk 'length < 40' …` to `awk 'length < 20' …`. The `nl` ("less
  than 20 characters") is unchanged. icalfa's gold therefore contradicts its own query.
- **150, 190:** the `nl` was reworded from "symbolc link in the …" to a more explicit wording.
  The gold is unchanged.
- **284:** the new `nl` names the output file `textfile1_reverse_sorted.txt`. The gold is
  unchanged.

**Decision (2026-11-26, from the team):** pin `aa717c64` for every phase.

- **Why:** at this revision each prompt is exactly the query that icalfa scores. Train is the
  same in both revisions.
- **Reported as limitations:** the 5 revised rows, and the flawed gold on task 100.
- **Sensitivity:** every summary adds a block on the 295 rows that were not revised.

| # | What | Command | Where | Result |
|---|---|---|---|---|
| 7 | Alignment check at the pinned revision (default) | `python -m eval_nl2bash.check_alignment --out runs/eval_nl2bash/phase1/alignment.json` | macOS | ALIGNED, 300/300 on every field. Test rows sha256 `fba60f51…8510` (now checked in `load_test`) |
| 8 | Unit tests after the change | `python -m unittest eval_nl2bash.tests.test_icalfa_scorer` | macOS, CPU | 15/15 pass |

**Not run yet:** `setup_linux.sh`, Docker image builds, Ollama, and the judge validation
(`validate_benchmark score`). None of these can run on the macOS host: there is no Linux,
Docker is not running, and there is no CUDA.
