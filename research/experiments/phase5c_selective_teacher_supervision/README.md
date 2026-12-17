# Which teacher signals should we keep?

Base: `3df75c2bbed0bee6677475f80300a5c44b85fef7`. Branch: `research/phase5c-selective-supervision`. Read `PROTOCOL.md` before interpreting any table. No training example, model weights, cache, dialogue or generated text belongs in this directory. **`interim/` is a historical checkpoint**, not a completed comparison. It recomputes 18 earlier endpoints from the original per-document records and contains a snapshot of the ledger. Only `results/` plus `modern_test_lock.json` and a validated `main.pdf` represent the expanded study.

## What to open

- `samsum_data.json`, `samsum_protocol.json`: official archive checksum, split audit, pilot and budget. `formula_check.json`, `qwen_numerical_check.csv`: analytic/oracle tests versus actual optimizer differences (deterministic attention, different GPUs, not full trajectory equivalence).
- `<task>_screen.json`, `<task>_confirmation.json`: terminal short-screen dev values, full-budget seed-42 result and seeds to confirm. `promotion.json`: separate development and feasibility decision. A missing record means that decision has not been made. `modern_test_lock.json` is written before new tests and lists checkpoint digests, not just names.
- `results/results_multiseed.csv`, `paired_effects.csv`, `evidence_index.csv`: scores, paired per-seed differences and document intervals, hashes. `budget.csv`: actual charges plus live reservations in separate columns. `optimization.csv` includes probes and screens; never pool these with endpoints. `timing_blocks.csv` retains warm-up, `timing.csv` uses the final three blocks. `SUMMARY_ZH.md` and `pdf_qa.json` accompany the final build.
- The manuscript is in `论文投稿/conference_phase5c/` using the earlier unmodified `svproc` class and bibliography style. `interim.pdf` labels unfinished comparisons explicitly. The previous manuscript stays in `conference_phase5b/`. The local instructions file `CODEX_NEXT_ROUND.md` was available; the named historical revision patch and revised PDF were not found. This is a separate reconstruction, not an asserted patch merge.

`document_crosswalk.csv` counts documents, not seed-document pairs. Its 3 by 3 counts use only shared generation IDs after averaging paired differences within document. A ROUGE tie is not a string equality check. `timing_health.csv` samples each timing process about every two seconds, including startup. It is not step-level telemetry; no thermal sample is used for model selection or to discard time windows.

## Reproduction on a fresh workspace

The scripts resolve the repository from their own paths. GPU work is limited to the existing 197 container. Do **not** rerun a completed ledger or bypass reservations. Required: Phase 5 pinned `modern_assets.json`, `modern_data.json`, the files they hash, the teacher and three original Qwen S0 under `outputs/phase5/modern_runs/`, and prior `outputs/phase5b/{modern_runs,modern_evaluation}`. These are not in Git. The existing experiment used Python 3.12, PyTorch 2.6.0a0 NVIDIA, Transformers 4.51.3, PEFT 0.15.2 and rouge-score 0.1.2. Use `outputs/phase5/python_deps` on `PYTHONPATH`. The model and tokenizer calls are offline.

Obtain `corpus.7z` from the URL in `samsum_data.json` under the authors' research license. Extract the original `train/val/test.json` into `outputs/phase5c/raw/`. For the independent content check also supply `train.csv`, `validation.csv` and `test.csv` from the pinned mirror revision in the same directory. The preparer checks the archive digest and the nonempty normalized pairs by dialogue ID. A mismatch stops execution. Keep all documents on the approved storage. The experimental split is not a redistributed copy of SAMSum.

In the 197 container, from the project root (use the workspace wrapper on the workstation):

```sh
P5C=research/experiments/phase5c_selective_teacher_supervision/scripts
env CUDA_VISIBLE_DEVICES= python -B "$P5C/check_loss.py"
env CUDA_VISIBLE_DEVICES= python -B "$P5C/prepare_samsum.py"
python -B "$P5C/probe.py" 0 gate
python -B "$P5C/probe.py" 2 current
python -B "$P5C/probe.py" 2 decomposed
python -B "$P5C/dispatch.py" start
```

Use only idle, healthy devices. The example above avoids the original throttled card. A fresh replication needs its own separate workspace without the recorded decision JSONs or prior Phase 5C outputs; immutable originals deliberately prevent replay or overwrite. The historical failed attempt on device 3 is not required for reproduction. `jobs.py` builds the dependency graph. The selected full-budget neighbor is determined separately per task. `budget.py` only reads receipts when invoked without a launcher. Evaluation runs only after all decisions and checkpoint digests have been locked.

From the workstation repository root, using NumPy, Matplotlib, PyMuPDF and TeX Live:

```sh
P5C=research/experiments/phase5c_selective_teacher_supervision/scripts
python3 -B "$P5C/budget.py"
python3 -B "$P5C/logit_check.py"
python3 -B "$P5C/build.py" --primary
```

`build.py --primary` verifies the 18 reused endpoints, all 25 locked student evaluations and the complete SAMSum teacher NLL (no partial generation score). Its budget snapshot contains the original 66 receipts including both failures. The optional post-lock work is outside that snapshot. The stage is recorded in `results/pdf_qa.json`. Once the additional jobs finish, omit `--primary` to charge all jobs, include the separately recovered teacher and write the sensitivity pair and dev audits. A full report cannot be replaced with a primary-only build. For a checkout without local model outputs, use `latexmk -pdf main.tex` from the paper directory. The supplied vector PDF is generated by `paired_plot.py` from `results/paired_effects.csv`.

Under `outputs/phase5c/`, see `ledger.jsonl` (last row per job wins), `dispatch.log`, `logs/`, `modern_runs/<run>/{config,selection,summary}.json`, `metrics.jsonl`, `modern_evaluation/<run>_{s0,best}/`, and `timing_windows.jsonl`. The first three hash-ordered generations per method remain in `cases_results.jsonl`. `matched_dev.csv` checks both schedules and data identities. In `paired_effects.csv` a positive gain is lower NLL for the method; relative perplexity change is 100 times exp(−gain) minus 100. The NLL intervals use a document ratio bootstrap, added post hoc. The original ROUGE intervals resample document means. Neither interval bootstraps student seeds or teachers.

The post-lock order in `FOLLOWUP.md` uses `python -B scripts/followup.py smoke`, then `python -B scripts/followup.py complete` in the 197 environment, with the same local dependencies and data roots as above. These are not restart instructions for a live queue. Historical failures are preserved. The interrupted teacher prefix and teacher-forced NLL must pass their original hashes. A new pair is locked separately in `teacher123_test_lock.json`. The follow-up clock stops admitting jobs at 41.92 aggregate hours, well within the 60-hour parent cap. A stopped or changed job is never silently retried. Set `outputs/phase5c/hold_followup` to stop new admissions after active jobs.

The one-shot workstation-only `finish.py watch --base <exact-primary-commit> --push` checks branch, source integrity and empty index, waits for completed evaluations (including the separate recovery receipt), then builds and validates the PDF. Only the output allowlist is eligible for upload. The watcher checks the remote before pushing and verifies the SHA afterwards; no force push, no server-side Git. A local `outputs/phase5c/hold_closeout` cancels waiting. Deadline: 18 wall hours. A failed job or changed source requires inspection. Automated PDF checks are not visual sign-off. A new checkout can always build the checked-in version directly with LaTeX.
