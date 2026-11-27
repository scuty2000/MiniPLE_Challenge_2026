# Track E SFT experiment ledger

**Project:** assistant-only fine-tuning of the supplied 50B MiniPLE checkpoint on NL2Bash/InterCode-ALFA  
**Repository:** `/home/scutigliani/Desktop/università/miniple_challenge`  
**Branch / evaluation HEAD:** `feature/sft` at `ca2e31c9f54a71a400346aff2e9726f3cf269e17`  
**Report:** [`docs/sft/report.md`](report.md)  
**Status:** training comparison complete; evaluation complete for base, curated, and control, including both `icalfa` judges and the combined per-arm reports.  
**Documentation only:** no data, model, training, or evaluation output was modified by this ledger or the report.

## 1. Fixed conditions

| Item | Value |
|---|---|
| Base checkpoint | `baselines/50b/final_l3_mix.pt`, SHA256 `957249a427b31e4237063cdc70d789551da6971c3da106a27a8c623d043a7898`, 1,407,273,863 bytes; internal `step=305174`, while `evaluation_metadata.json`/`l2_ce.json` label it 305175 (metadata-label difference; same checkpoint) |
| Inherited pretraining budget | 49,999,872,000 tokens (base step 305,174; 305,175 scheduled updates) |
| Tokenizer | `baselines/validation/tokenizer.json`, SHA256 `78025606dd6a505cd74f4b187866bf5540ee83239131aa2f1ddefdfd2e104272` |
| Frozen validation | `baselines/validation/val_l2.bin`, SHA256 `cd9b0e5cbf20e45922905d249a1dfe397d66abe886aa622d2632eaeb604e81a8` |
| Seed | 1337 |
| Code revisions | Training `32c4fa020db768bdefda132ab999b58fc42d7efe` (dirty SFT worktree); evaluation `ca2e31c9f54a71a400346aff2e9726f3cf269e17`; data pipeline `c5e69ef68b7edf6f7fb32fd50d399354256c9a4e` |
| Template | `<|bos|><|user_start|>Write a bash command for: {NL}<|user_end|><|assistant_start|>{BASH}<|assistant_end|>` |
| Training GPU | NVIDIA RTX 3090 24 GiB, UUID `5043b069-a874-2bbc-de57-4d6889d6aff9`, driver `580.178.04` |
| Training software | Python 3.13.18, PyTorch 2.8.0+cu128, CUDA 12.8; SDPA attention, chunked linear CE; no FlashAttention/Liger in the training environment |
| Evaluation software | Python 3.13.18, PyTorch 2.8.0+cu128; FlashAttention/Liger for generation; icalfa 0.3.6; Docker 29.10.1; legacy Ollama `mxbai-embed-large:latest` (digest `468836162de7f81e`, 1,024 dims) for `embed`, no truncating proxy |

The only intentional difference between the two full training arms is the training split. The comparison is the **full curated recipe** versus a **token-matched random control**, not an isolated filter effect.

## 2. Run inventory

| ID | Kind | Path | Status |
|---|---|---|---|
| T0 | Pilot, curated | `runs/sft_pilot_curated` | Complete, 30 updates; pipeline/learning-rate check, not a result |
| T1 | Full, curated | `runs/sft_curated_full` | Complete, 872 unique updates; one restart with 20 replayed updates |
| T2 | Full, control | `runs/sft_control_full` | Complete, 775 updates |
| E1 | Eval, curated | `runs/eval_nl2bash/curated` | Complete: TF-IDF, `embed`, classic, masked CE, NL2Bash, retention |
| E2 | Eval, control | `runs/eval_nl2bash/control` | Complete: TF-IDF, `embed`, classic, masked CE, NL2Bash, retention |
| E3 | Eval, base | `runs/eval_nl2bash/base` | Complete: TF-IDF, `embed`, classic, masked CE, NL2Bash, retention |
| E4 | Old-code eval pilot | `runs/eval_nl2bash/curated_oldcode` | Superseded; 10-task TF-IDF only, 18/300 exact match on an older generation |
| — | Combined report | `runs/eval_nl2bash/report_curated`, `runs/eval_nl2bash/report_control` | Complete evaluation-only records (training fields null); full records in `docs/sft/eval/` |

## 3. Training entries

### T0 — Curated pilot (30 updates)

| Field | Value |
|---|---|
| Purpose | Check mask/shift/loss/optimizer/eval plumbing and that the model learns before committing the full budget |
| Config | `train_curated`, 30 updates, micro-batch 8 × accum 4, AdamW LR `1e-4`, Muon LR `2e-4`, warmup 5, eval/save every 10, log every 1, max seq 2048, BF16, seed 1337 |
| Command | Launcher-equivalent `scripts/train_sft.sh` with `OUT_DIR=runs/sft_pilot_curated`, `TRAIN_SPLIT=train_curated`, `MAX_STEPS=30`, `WARMUP_STEPS=5`, `EVAL_INTERVAL=10`, `SAVE_INTERVAL=10`, `LOG_INTERVAL=1`; exact argv is in `run_config.json` |
| Code revision | `32605e76551d99c7b9e0f3aaad36db0c4203d15f` (dirty); source hashes `train_sft.py=bef14f…`, `model.py=e2218b…`, `muon.py=1e97ad…`, `data_pipeline/chat.py=66abd5…` |
| Data | `train_curated.jsonl`, SHA256 `bfe0b11e…a47111`; 27,899 rows available, 960 consumed |
| Tokens | 40,855 non-padding input; 16,963 assistant targets; 30 updates; `repeated_examples=0` |
| Checkpoint | `runs/sft_pilot_curated/best_dev.pt`, SHA256 `e62ad156533994abf2bbdde84b3f819df153af5b4d10d372116e6996a23f4fbe` |
| Time / memory | 52.4 s active (0.0146 GPU-h); peak 3.09 GiB allocated / 3.53 GiB reserved; median 147.2 examples/s |
| Dev CE | 2.667047 at step 10, 2.326662 at 20, 2.210886 at 30 (ppl 9.1238); best = final |
| Decision | Training path works; proceed to one full epoch. Not used as evidence for curation. |

### T1 — Curated full run (872 unique updates)

| Field | Value |
|---|---|
| Hypothesis | At 489,884 assistant tokens, the curated recipe improves NL2Bash assistant CE/functional accuracy over a random sample of the same clean pool |
| Config | `train_curated`, one epoch, 872 updates, micro-batch 8 × accum 4, AdamW LR `1e-4`, Muon LR `2e-4`, weight decay 0.1 (Muon only), betas 0.9/0.95, Muon momentum 0.95, 5 NS steps, warmup 50, linear decay, grad clip 1.0, max seq 2048, BF16 autocast with FP32 masters, SDPA/chunked, seed 1337 |
| Command | Launcher-equivalent `scripts/train_sft.sh` with `OUT_DIR=runs/sft_curated_full`, `TRAIN_SPLIT=train_curated`, `MAX_STEPS=0`, `WARMUP_STEPS=50`, `EVAL_INTERVAL=100`, `SAVE_INTERVAL=100`, `LOG_INTERVAL=10`, `SEED=1337`, `DTYPE=bf16`; exact argv is in `run_config.json`. The run was resumed with `--resume runs/sft_curated_full/last_state.pt`. |
| Code revision | `32c4fa020db768bdefda132ab999b58fc42d7efe` (dirty); same source hashes as T0 for `train_sft.py`, `model.py`, `muon.py`, `data_pipeline/chat.py` |
| Data | `train_curated.jsonl`, SHA256 `bfe0b11e97e08ce32b28c122ae9541a0d2a1851f4619b3eadaf8e8caa1a47111`; 27,899 rows; 1,214,629 encoded tokens; 1,186,730 non-padding input; 489,884 assistant |
| Dataset manifest | SHA256 `d73713a3f6740b1983dae568e60c18d80760a49054203fa2adbb90c25262fc0c` |
| Updates | 872 unique; 892 executed including replay; one epoch; `epochs_completed=1`; `repeated_examples=0` (next-epoch repeats only, not restart replay) |
| Restart | First segment executed through step 620, saved state at step 600; resumed at step 600; **20 replayed updates**, 640 examples, 27,165 input tokens (+2.29%), 11,069 assistant targets (+2.26%) |
| Actual executed exposures | `optimizer_updates_executed=892`; 28,539 example exposures; **1,213,895 non-padding input tokens**; **500,953 assistant targets**; `replayed_tokens=38,234`; matches `docs/sft/eval/result_curated.json` |
| Checkpoints | `best_dev.pt` = `last.pt`, step 872, SHA256 `02f133e3a2136352a4fb71e4b20dbb85274bcc2136d49fc0b2606b9146a85328`, 586,062,197 bytes; `last_state.pt` SHA256 `d79a2a6dc38b40522dab963185b7ddcbcf5530fec91785e2646de1a6e9f268aa` |
| Time / memory | Observed active 161.4 s (first segment start-to-last-log, a lower bound) + 123.9 s (reported resume segment) = 285.3 s (0.0793 GPU-h); wall-clock 9,869 s including 2 h 39 min downtime; peak 4.55 GiB allocated / 4.91 GiB reserved; median 142.6 examples/s, 6,017 input tok/s, 2,465 assistant tok/s |
| Dev CE | 1.683721 at 100, 1.402362 at 200, 1.261347 at 300, 1.206791 at 400, 1.167443 at 500, 1.104573 at 600, 1.063435 at 700, 1.034364 at 800, **1.026832 at 872** (training evaluator); standalone `val_loss` 1.026670 (ppl 2.791754) |
| Decision | Training completed; **negative dev result**: the curated arm is worse than control at every shared checkpoint. Proceed to full evaluation, but do not claim a curation benefit on likelihood. |

### T2 — Control full run (775 updates)

| Field | Value |
|---|---|
| Hypothesis | Same as T1, control arm: random sample of `train_clean` without curation, matched to the curated assistant-token budget |
| Config | Identical to T1 except `train_split=train_control_matched`; 775 updates; `max_steps=0` |
| Command | Launcher-equivalent `scripts/train_sft.sh` with `OUT_DIR=runs/sft_control_full`, `TRAIN_SPLIT=train_control_matched`, same other variables; exact argv in `run_config.json` |
| Code revision | `32c4fa020db768bdefda132ab999b58fc42d7efe` (dirty); same source hashes |
| Data | `train_control_matched.jsonl`, SHA256 `08cea97c2cf911bae102765fef53965541732a65c291b4dcf774243a83511104`; 24,777 rows; 1,198,646 encoded tokens; 1,173,869 non-padding input; 489,875 assistant |
| Dataset manifest | SHA256 `997a2635527b1a2e4d6e1e664f29fa96117513efc022c1d0725435d4bce44b1e` |
| Updates | 775; one epoch; `epochs_completed=1`; `repeated_examples=0`; no restart |
| Actual executed exposures | `optimizer_updates_executed=775`; 24,777 example exposures; **1,173,869 non-padding input tokens**; **489,875 assistant targets**; `replayed_tokens=0`; matches `docs/sft/eval/result_control.json` |
| Checkpoints | `best_dev.pt` = `last.pt`, step 775, SHA256 `9d8325afbc28f6693472db46196e013e1e4a80c74d0240754465990b4483498b`, 586,062,133 bytes; `last_state.pt` SHA256 `c452b334d83a96d13ff1ff2781787a514e2f16e73401377d26514aa08dde028c` |
| Time / memory | 221.0 s active (0.0614 GPU-h); peak 6.80 GiB allocated / 7.25 GiB reserved; median 142.4 examples/s, 6,769 input tok/s, 2,811 assistant tok/s |
| Dev CE | 1.440212 at 100, 1.277096 at 200, 1.168689 at 300, 1.102366 at 400, 1.042002 at 500, 0.998567 at 600, 0.967883 at 700, **0.959905 at 775** (training evaluator); standalone `val_loss` 0.959952 (ppl 2.611572) |
| Decision | Control is better on dev CE at every shared checkpoint; this is the primary negative result for the curation bundle. Full evaluation run. |

## 4. Evaluation entries

### E1 — Curated evaluation

| Step | Command / path | Result |
|---|---|---|
| ALFA generation | `python -m eval_nl2bash.generate_predictions --checkpoint runs/sft_curated_full/best_dev.pt --model-kind sft --test alfa --out runs/eval_nl2bash/curated/predictions.jsonl` | 300 rows; 9 `no_stop`, 0 multiline, 0 empty; predictions SHA256 `ec19a8e6…b218fc`; 25 s |
| ALFA `icalfa` TF-IDF | `python -m eval_nl2bash.icalfa_scorer --predictions runs/eval_nl2bash/curated/predictions.jsonl --mode tfidf --out-dir runs/eval_nl2bash/curated/icalfa` | 56/300 = 18.67% [14.33, 23.33], 0 benchmark errors; 538 s; summary SHA256 `211ca6d6…eb6ec2` |
| ALFA `icalfa` `embed` | Same command with `--mode embed`; successful separate run after Ollama became available | 80/297 = 26.94% [21.89, 31.99] excluding errors; 80/300 = 26.67% [21.67, 31.67] errors-as-wrong; 3 benchmark errors (tasks 77, 216, 231); 568 s; summary SHA256 `dbf453f1083d544c6dab5322606945926bb673b1c7f11611e7c5dc9032a680a2`; `judge_backend=ollama-legacy` |
| ALFA classic | `python -m eval_nl2bash.classic_metrics --predictions runs/eval_nl2bash/curated/predictions.jsonl --nl2bash-root ../nl2bash_ext --out-dir runs/eval_nl2bash/curated/classic` | Exact 19/300 = 6.33%; template 32/300 = 10.67%; syntax 293/300 = 97.67%; string 21/300 = 7.00%; covered template 31/249 = 12.45%; 5 s |
| ALFA masked CE | `python -m eval_nl2bash.val_loss --checkpoint runs/sft_curated_full/best_dev.pt --split alfa_icalfa --out runs/eval_nl2bash/curated/masked_loss_test.json` | CE 0.940659, ppl 2.561670, 6,299 supervised tokens; audit-clean 288 tasks CE 0.946319 |
| Dev masked CE | Same with `--split dev --out runs/eval_nl2bash/curated/masked_loss_dev.json` | CE 1.026670, ppl 2.791754, 10,654 supervised tokens; audit-clean 418 items CE 1.090941 |
| NL2Bash generation | `--test nl2bash --out runs/eval_nl2bash/curated/nl2bash/predictions.jsonl` | 606 rows; 19 `no_stop`, 0 multiline, 0 empty |
| NL2Bash classic | `--out-dir runs/eval_nl2bash/curated/nl2bash/classic` | Exact 29/606 = 4.79%; template 68/606 = 11.22%; syntax 595/606 = 98.18%; string 35/606 = 5.78% |
| NL2Bash masked CE | `--split test_nl2bash --out runs/eval_nl2bash/curated/nl2bash/masked_loss.json` | CE 1.002272, ppl 2.724465, 12,373 supervised tokens |
| Retention | `python scripts/evaluate.py --checkpoint runs/sft_curated_full/best_dev.pt --data-dir baselines/validation --out runs/eval_nl2bash/curated/retention/benchmarks.json` | HellaSwag 31.03/35.69; PIQA 63.44/62.73; ARC-E 49.37/46.72; ARC-C 25.17/26.54 (acc/acc_norm, %); 96 s |
| Frozen L2 CE | `python scripts/evaluate_loss.py --checkpoint runs/sft_curated_full/best_dev.pt --data-dir baselines/validation --batch-size 20 --out runs/eval_nl2bash/curated/retention/l2_ce.json` | CE 3.734406, ppl 41.8631; 128 × 2048, BF16, batch 20, FlashAttention/Liger |
| Decision | Curated is better than control on ALFA classic and slightly better on TF-IDF, but the primary `embed` judge is a 78–78 tie (p = 1.0); do not claim benchmark superiority. Curated `embed` completed separately after Ollama became available. |

### E2 — Control evaluation (complete)

| Step | Command / path | Result |
|---|---|---|
| ALFA generation | `--checkpoint runs/sft_control_full/best_dev.pt --test alfa --out runs/eval_nl2bash/control/predictions.jsonl` | 300 rows; 11 `no_stop`, 0 multiline, 0 empty; predictions SHA256 `45dd5659…58d2b4`; 22 s |
| ALFA TF-IDF | `python -m eval_nl2bash.icalfa_scorer --predictions runs/eval_nl2bash/control/predictions.jsonl --mode tfidf --out-dir runs/eval_nl2bash/control/icalfa` | 51/300 = 17.00% errors-as-wrong; 51/299 = 17.06% excluding the task-185 error; 1 benchmark error (task 185, `list index out of range`); 579 s; summary SHA256 `733581fd…a3bec2` |
| ALFA `embed` | Same with `--mode embed` | 78/300 = 26.00% errors-as-wrong; 78/293 = 26.62% excluding errors; 7 errors: tasks 0,77,91,99,231,236 (512-token legacy endpoint) and 185 (`list index out of range`); `judge_backend=ollama-legacy`; 755 s; summary SHA256 `12965454…fc01ed6` |
| ALFA classic | `--out-dir runs/eval_nl2bash/control/classic` | Exact 16/300 = 5.33%; template 24/300 = 8.00%; syntax 289/300 = 96.33%; string 17/300 = 5.67%; covered template 22/249 = 8.84% |
| ALFA masked CE | `--split alfa_icalfa --out runs/eval_nl2bash/control/masked_loss_test.json` | CE 0.902637, ppl 2.466098, 6,299 supervised tokens; audit-clean 288 tasks CE 0.910700 |
| Dev masked CE | `--split dev --out runs/eval_nl2bash/control/masked_loss_dev.json` | CE 0.959952, ppl 2.611572, 10,654 supervised tokens; audit-clean 418 items CE 1.025530 |
| NL2Bash generation/classic/CE | `--test nl2bash`; classic; `--split test_nl2bash` | 606 rows, 21 `no_stop`; exact 39/606 = 6.44%; template 86/606 = 14.19%; syntax 592/606 = 97.69%; CE 0.926279, ppl 2.525096 |
| Retention | `scripts/evaluate.py` with control checkpoint | HellaSwag 31.25/35.94; PIQA 63.76/63.28; ARC-E 51.43/48.74; ARC-C 24.15/27.90 (acc/acc_norm, %) |
| Frozen L2 CE | `scripts/evaluate_loss.py` with control checkpoint | CE 3.619885, ppl 37.3333 |
| Decision | Control is better on dev/ALFA/NL2Bash masked CE, NL2Bash exact/template, and most retention metrics; curated is better on ALFA classic and slightly better on ALFA TF-IDF. The primary ALFA `embed` judge is a 78–78 tie (p = 1.0). |

### E3 — Base evaluation (complete)

| Step | Command / path | Result |
|---|---|---|
| Overall | `bash eval_nl2bash/run_all.sh base baselines/50b/final_l3_mix.pt runs/eval_nl2bash/base ../nl2bash_ext data/nl2bash/processed` | rc=0; started 2026-11-27 00:23:00 UTC, finished 00:44:11 UTC; 1,271 s |
| ALFA generation | `runs/eval_nl2bash/base/predictions.jsonl` | 300 rows; 29 s; predictions SHA256 `6f496638df58ea457bacdaba2d245ed6254cfe5a0c8098ea1d88936b81b9e68e` |
| ALFA TF-IDF | `runs/eval_nl2bash/base/icalfa/summary_tfidf.json` | 1/300 = 0.33% [0.00, 1.00], 0 errors; 521 s; summary SHA256 `6c4f90417113402dd307326806225f0a55c2b628283ff4281a1f60efe22a91ac` |
| ALFA `embed` | `runs/eval_nl2bash/base/icalfa/summary_embed.json` | 5/297 = 1.68% [0.34, 3.37] excluding 3 errors (tasks 77, 231, 236); 5/300 = 1.67% [0.33, 3.33] errors-as-wrong; 574 s; summary SHA256 `719a3cb3e53e002c051b310b76fa0b1b30c9770c9f5d1c45f8703b02c7945390` |
| ALFA classic | `runs/eval_nl2bash/base/classic/classic_summary.json` | Exact 0/300 = 0.00%; template 0/300 = 0.00%; syntax 293/300 = 97.67%; bashlint-covered template 0/249; 4 s |
| ALFA masked CE | `runs/eval_nl2bash/base/masked_loss_test.json` | CE 3.968780, ppl 52.9199, 6,299 supervised tokens; audit-clean 288 tasks CE 3.964926; 6 s |
| Dev masked CE | `runs/eval_nl2bash/base/masked_loss_dev.json` | CE 4.110601, ppl 60.9833, 10,654 supervised tokens; audit-clean 418 items CE 4.059043; 5 s |
| NL2Bash generation | `runs/eval_nl2bash/base/nl2bash/predictions.jsonl` | 606 rows; 27 s |
| NL2Bash classic | `runs/eval_nl2bash/base/nl2bash/classic/classic_summary.json` | Exact 0/606 = 0.00%; template 1/606 = 0.17% [0.00, 0.49]; syntax 594/606 = 98.02% [96.86, 99.01]; 7 s |
| NL2Bash masked CE | `runs/eval_nl2bash/base/nl2bash/masked_loss.json` | CE 4.096367, ppl 60.1215, 12,373 supervised tokens; 5 s |
| Retention | `runs/eval_nl2bash/base/retention/benchmarks.json` | HellaSwag 33.02/39.07; PIQA 67.52/66.65; ARC-E 58.38/52.15; ARC-C 25.77/27.90 (acc/acc_norm, %); 86 s |
| Frozen L2 CE | `runs/eval_nl2bash/base/retention/l2_ce.json` | CE 2.799646, ppl 16.4388; 7 s; `step` label 305175, internal checkpoint step 305174 (metadata-label difference; same SHA256/weights) |
| Decision | — | Base is far below both SFT arms on ALFA/NL2Bash functional and exact metrics, but retains more on HellaSwag, PIQA, ARC-Easy and ties control on ARC-Challenge `acc_norm`; base L2 is also lower. The base standalone L2 corroborates the supplied 2.799718 to 7e-5. |

### E4 — Superseded old-code evaluation pilot

`runs/eval_nl2bash/curated_oldcode` contains an earlier generation and a 10-task TF-IDF pilot on the same SFT checkpoint:

- predictions SHA256 `7865970b…db0d80`, generated before the evaluation-pipeline update; 8 `no_stop`;
- classic metrics: exact 18/300 = 6.00%, template 31/300 = 10.33%, syntax 293/300 = 97.67%;
- 10-task TF-IDF: 2/10 = 20.0%, 0 errors, 21 s;
- retention: 31.03/35.69 HellaSwag, 63.44/62.73 PIQA, 49.37/46.72 ARC-E, 25.17/26.54 ARC-C; L2 CE 3.734406.

This is a **superseded pilot**, not a reportable result. It is preserved because the older generation produced 18 exact matches vs 19 in the final run; the difference is a code/decoding change, not a model change. It should not be quoted as the curated result.

## 5. Statistical comparisons

All tests are exact two-sided McNemar/binomial on paired predictions; p-values are unadjusted. The `embed` comparison uses the 292 tasks scored `ok` by both SFT arms; the TF-IDF comparison uses 299.

| Metric | Curated | Control | Discordant (curated-only / control-only) | p |
|---|---:|---:|---:|---:|
| ALFA `icalfa` embed (292 shared) | 78 | 78 | 30 / 30 | **1.000** |
| ALFA `icalfa` TF-IDF (299 shared) | 55 | 51 | 22 / 18 | 0.636 |
| ALFA exact | 19 | 16 | 9 / 6 | 0.607 |
| ALFA template | 32 | 24 | 15 / 7 | 0.134 |
| ALFA syntax | 293 | 289 | 7 / 3 | 0.344 |
| NL2Bash exact | 29 | 39 | 9 / 19 | 0.087 |
| NL2Bash template | 68 | 86 | 16 / 34 | **0.0153** |
| NL2Bash syntax | 595 | 592 | 12 / 9 | 0.664 |

The primary `embed` judge is a tie. The NL2Bash template difference is the only unadjusted p < 0.05 and favors the control; it does not survive an eight-test Bonferroni correction (0.05/8 = 0.00625; 0.0153 × 8 ≈ 0.12). After removing the 12 ALFA tasks near-duplicated by either arm, the TF-IDF comparison leaves 287 paired tasks, curated 52 vs control 49 (21/18 discordant, p = 0.749). The report treats this as inconclusive, not as a curated win. SFT vs base is decisive on ALFA: embed 80 vs 5 (p = 7.3e-20) and 78 vs 5 (p = 2.7e-19); TF-IDF p ≈ 1e-17/1e-15.

## 6. Data audit

Recomputed on the final frozen splits and persisted at `docs/sft/eval/audit-clean.json` (own SHA256 `9b9b024b34ca4a12491ea4a22157abba3f993c10b4e22eab160635495cad366f`; internal audit-file hashes are in that record). Matcher: character 3-gram Jaccard ≥ 0.7 on both NL and command; exact normalized matches removed. Table gives flagged training rows / held-out items touched.

| Arm | ALFA test | NL2Bash test | `dev` |
|---|---:|---:|---:|
| `train_curated` | 5 / 5 | 117 / 103 | 92 / 73 |
| `train_control_matched` | 13 / 11 | 188 / 142 | 166 / 100 |

Exact normalized matches are zero in every cell. The control has more near neighbours, which is a confound for its lower dev/ALFA CE. Audit-clean ALFA excludes 12 union tasks (indices 60, 112, 127, 174, 211, 236, 249, 254, 256, 264, 265, 280), leaving 288 tasks / 6,027 supervised tokens: base CE 3.964926, curated 0.946319, control 0.910700. Audit-clean dev excludes 108 union items, leaving 418 items / 8,751 tokens: base CE 4.059043, curated 1.090941, control 1.025530. The older `eval_nl2bash/results/data_audit/` record predates the final alignment (30,271 curated rows, 573 dev rows) and must not be quoted as current.

## 7. Negative results and failed pilots (preserved)

1. **Curated dev CE is worse than control at every shared checkpoint.** Final 1.026832 vs 0.959905 (training evaluator); standalone 1.026670 vs 0.959952. The gap survives the lexical audit: on 418 dev items touched by neither arm, base 4.059043, curated 1.090941, control 1.025530.
2. **Curated ALFA TF-IDF advantage is not significant.** 56/300 vs 51/300; on 299 shared tasks 55 vs 51, p = 0.636. With audit filtering, 52 vs 49 on 287 tasks, p = 0.749.
3. **Control is better on NL2Bash exact/template and all masked-CE measurements.** NL2Bash template 86/606 vs 68/606, p = 0.0153 unadjusted; masked CE 0.9263 vs 1.0023. The template result does not survive an eight-test Bonferroni correction.
4. **Both SFT arms forget.** Curated L2 CE 3.7344 vs base 2.799646; control 3.6199. HellaSwag `acc_norm` 35.69/35.94 vs base 39.07; ARC-Easy 49.37/51.43 vs base 58.38.
5. **Curated `embed` initially failed for an environmental reason, then completed.** At 23:55 UTC on 26 November, Ollama was not reachable and the scorer exited immediately. A separate run after Ollama became available completed 300/300 with 80/297 = 26.94% excluding three 512-token errors. The initial failure is preserved as an infrastructure failure, not a model result.
6. **`embed` benchmark errors differ by model.** Curated 3 (77, 216, 231), base 3 (77, 231, 236), control 7 (0, 77, 91, 99, 185, 231, 236). Six of control's seven are the legacy 512-token limit; task 185 is the icalfa list-index bug. Errors-as-wrong and excluding-errors numbers differ.
7. **Restart replay.** The curated run executed 20 updates twice because the saved state lagged the log. The canonical result is 872 updates; the compute and token exposure including replay are reported explicitly.
8. **Old-code evaluation pilot is superseded.** The 10-task TF-IDF result (2/10) and 18/300 exact match from the older generation are not the final result.
9. **Verification status.** `tests.test_nl2bash_data` passes 25/25 after correcting one stale whitespace expectation (test-only; no template/training/evaluation semantics changed); `eval_nl2bash/tests` reports 62 tests OK with 3 network-dependent skips; `tests.test_sft` passes 40 tests with 1 skip. No unresolved test failures.

## 8. Decisions

| Date / stage | Decision | Reason |
|---|---|---|
| 2026-11-26 | Use `train_curated` and `train_control_matched` at 489,884/489,875 assistant tokens | Frozen data pipeline's primary comparison; same tokenizer/template/seed |
| 2026-11-26 | Use 872/775 updates, one epoch, no packing | Data contract; no next-epoch repeats; final short update |
| 2026-11-26 | Resume curated from step 600 after the interruption | Last saved full state; resume checks passed; 20 replayed updates documented |
| 2026-11-26 | Keep `best_dev.pt` = final update | Dev improved monotonically; no early stopping |
| 2026-11-26 | Report curated TF-IDF/classic/masked/NL2Bash/retention; curated `embed` initially unavailable | Ollama was down at the first attempt; do not fabricate |
| 2026-11-27 | Complete curated `embed` separately | Ollama became available; 80/297 with 3 disclosed 512-token errors |
| 2026-11-27 | Report control/base `embed` with error accounting | Complete runs; 7/3 errors; legacy backend; errors-as-wrong and excluding-errors shown |
| 2026-11-27 | Do not claim curated superiority | Primary `embed` 78 vs 78, p = 1.0; TF-IDF p = 0.636; exact p = 0.607; NL2Bash template favors control p = 0.0153 unadjusted, not Bonferroni-significant |
| 2026-11-27 | Complete base and curated `embed`; report 3/7/3 benchmark errors separately | All 300 tasks attempted per model; valid embed denominators 297/293/297 (curated/control/base) |
| 2026-11-27 | Final decision: curation bundle not supported as a functional improvement at this budget | Embed tie p = 1.0; control better likelihood and NL2Bash template; no benchmark superiority claimed |

## 9. Status and optional future work

**Protocol deviations documented:** ALFA and NL2Bash are public development benchmarks with public test labels, not an instructor-held-out private test; the analysis plan was not preregistered; Track E's generic instruction-following requirement is operationalized as executable NL→Bash (InterCode-ALFA) rather than IFEval; only one seed was run; the `icalfa` embed judge used the legacy 512-token endpoint and has 3/7/3 benchmark errors. The base model uses a 5-shot plain prompt; SFT uses the chat template.

**The reported experiment is complete.** All training, base/SFT evaluation, both `icalfa` judges, retention, masked CE, and combined per-arm reports are complete. The only remaining items are optional future work, not unmeasured parts of the reported experiment:

- Utility-matched control (remove the per-utility `find` cap confound).
- Filter-by-filter curation ablation (syntax, placeholder, length, utility cap separately).
- At least two additional seeds (1338, 1339) for run-to-run variation.
- Adapter/full-fine-tuning comparison.
- Multi-turn/system-role SFT.
- Learning-rate/schedule sweep to study the retention drop.
- Human evaluation of generated commands.
- Semantic (not only lexical) decontamination audit.

Known provenance gaps that are not measurements: the exact shell history/interpreter path (argv is in `run_config.json`; the launcher-equivalent command is in the report) and the cause of the curated training interruption (no log/status record).

## 10. Reproduction pointers

- Data build: `prepare_nl2bash_data.py download` / `build` / `analyze`; split hashes in `docs/data/nl2bash/provenance.md`.
- Training: `scripts/train_sft.sh` with the environment variables in the report, section XI-B; exact argv in each `run_config.json`.
- Evaluation: `eval_nl2bash/run_all.sh sft <checkpoint> <out-dir> <nl2bash-root> <splits-dir>` for curated/control, and `eval_nl2bash/run_all.sh base baselines/50b/final_l3_mix.pt runs/eval_nl2bash/base ...` for base; full commands in `runs/eval_nl2bash/summary.md` and report section XI-B.
- Curated `embed` separate command: `python -m eval_nl2bash.icalfa_scorer --predictions runs/eval_nl2bash/curated/predictions.jsonl --mode embed --out-dir runs/eval_nl2bash/curated/icalfa`.
- Combined per-arm reports: `runs/eval_nl2bash/report_curated/` and `runs/eval_nl2bash/report_control/`; evaluation-only (`result_eval.json`, training fields null). Complete records: `docs/sft/eval/result_curated.json`, `docs/sft/eval/result_control.json`.
- Audit record: `docs/sft/eval/audit-clean.json` (own SHA256 `9b9b024b34ca4a12491ea4a22157abba3f993c10b4e22eab160635495cad366f`; internal audit file hashes are recorded there).
- Artifacts: `runs/sft_pilot_curated/`, `runs/sft_curated_full/`, `runs/sft_control_full/`, `runs/eval_nl2bash/{curated,control,base}/`.
- Checkpoint/source hashes are in the report, Tables III and XVII, and in each run's `run_config.json`/`dataset_manifest.json`.

## 11. Final cost

- Training: pilot 0.0146 + curated 0.0793 + control 0.0614 = **0.1553 GPU-h**.
- Evaluation single-GPU wall-clock (Docker/Ollama included, upper bound on GPU compute): curated standard 719 s + separate `embed` 568 s = 1,287 s = 0.3575 h; control 1,507 s = 0.4186 h; base 1,271 s = 0.3531 h; total 4,065 s = **1.1292 h**.
- Project total: **1.2845 GPU-h** (upper bound).

This ledger and the report are documentation additions; no data, model, training-output, or evaluation-output modification was performed.
