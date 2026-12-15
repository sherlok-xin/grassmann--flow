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

From the workstation repository root, using NumPy, PyMuPDF and TeX Live:

```sh
P5C=research/experiments/phase5c_selective_teacher_supervision/scripts
python3 -B "$P5C/budget.py"
python3 -B "$P5C/probe_report.py"
python3 -B "$P5C/layout_test.py"
python3 -B "$P5C/build.py"
```

`build.py` is CPU-only and refuses incomplete results. `--interim` is only for the historical pre-lock build. Once all sources are present, `latexmk -pdf main.tex` in the new manuscript directory works from the committed tables without any model. `layout_test.py` operates only in a temporary directory and is not evidence. Under `outputs/phase5c/`, see `ledger.jsonl` (last row per job wins), `dispatch.log`, `logs/`, `modern_runs/<run>/{config,selection,summary}.json`, `metrics.jsonl`, `modern_evaluation/<run>_{s0,best}/`, and `timing_windows.jsonl`. The first three hash-ordered generations per method remain in `cases_results.jsonl`. Intervals condition on all trained checkpoints; no seed bootstrapping. The optional dev analysis never selects models.

The one-shot local `finish.py` waits for a drained ledger, valid timing receipt and every locked endpoint, then invokes the same build. It checks the exact starting branch/commit, clean research sources and empty index. With `--push` only, it explicitly stages the decision files, generated result tables, LaTeX inputs and final PDF; no directory-wide add, force-push or remote Git command is used. The receipt is `outputs/phase5c/closeout.log`. `hold_closeout` there cancels a waiting closeout; `hold_healthy` separately prevents further GPU dispatch after active jobs. Deadline: 72 wall hours, not a GPU entitlement. A dead host, missing receipts, unexpected edits or failed checks require inspection. Automated PDF checks are not visual sign-off.
