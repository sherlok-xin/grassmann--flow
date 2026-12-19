# Execution, attribution and recovery

The workstation edits the shared checkout. GPU jobs use server 197 only;
the worker does not issue Git commands. No raw text, generations, offsets,
weights, checkpoints or large logs belong in Git. Calibration uses the
existing preparation training partition, not an additional corpus.
The distinct teacher training partitions, references, adapter and student
exposures follow the [parent](../phase5c_selective_teacher_supervision/).
See the pinned base revisions in [head_audit.json](head_audit.json),
the teacher, manifest, hook and parameter digests in [teacher_gate.json](teacher_gate.json),
and the parent evidence and lock in that experiment's results/ and modern_test_lock.json.
Data and model access are prerequisites: this is not a public redistribution.

## Order, not a request to rerun the live workspace

In the local project root, d=research/experiments/phase5d_boundary_channel.
The audit reads the BF16 storage header and checks all output rows bitwise.
The loaded teacher subsequently verifies tied weights, no bias, adapter keys
and equality of all alias IDs on GPU. The separate tokenizer EOS is 151643.

    python3 -B research/experiments/phase5d_boundary_channel/scripts/head_audit.py

On an isolated copy with the exact parent assets and receipts, create a
fresh outputs/phase5d and use the project wrapper from the mount parent.
For ACTION substitute smoke, then fit. Check both summaries; commit both
dev decisions locally before all. The preserved initial failure was an
original-head assertion applied to a modified head, not a fit selection.
The corrected smoke is called smoke_r1. Never erase a receipt for a retry.

    ./agent-tools/exec_grassmann.sh 'env PYTHONPATH=/workspace/grassmannflows/grassmann-flows/outputs/phase5/python_deps python -B -u grassmann-flows/research/experiments/phase5d_boundary_channel/scripts/dispatch.py ACTION'

The actual run used the detached form `dispatch.py start all` after
fc351cc. It starts with paired two-update probes and has one coordinator
lock. The receipt ledger is append-only; sum the last record per job,
not both reservation and completion. Wall time includes process startup,
checkpoint I/O and failures. Each child is independently time-limited.
An active reservation includes 30 seconds of slack; the reported charge
is actual process time plus one second. Parent 39.77755035 GPU h, additional
cap 19.95 (11.95 training category, 8 held back). Smol is admitted only
after SAMSum if both student reservations plus overhead fit with the
holdback intact. GPU 3 is excluded. No queue expansion on test results.

The worker compares S0, masks, plans, optimizer and source digests and
requires an independently reconstructed teacher dev loss within 0.0005.
Full student selection always includes step 0. The test phase requires
student_lock.json. It scores four teachers on gold prefixes and the first
128 prompts, all original CE/KD/Gate/Current students for decomposition,
and every newly selected student. The archived student total is retained
for the primary difference; independent replays must agree within 0.0005.
Non-final and marker parts use the replay and may differ by roundoff.
Paired document resampling: seed 20261218, 2,000 draws with replacement;
seed SD uses ddof=1. The original comparisons in the paper retain their
parent resamples. Student adaptation seeds are not independent teachers.

## Verification and publication

The locked analysis uses the archived evidence index to check generations.
After the first locked analysis, the following optional CPU-only check
was added for interpretation. Run it in the same private environment
to regenerate outputs/phase5d/prefix_audit.json if it is missing:

    ./agent-tools/exec_grassmann.sh 'env CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=/workspace/grassmannflows/grassmann-flows/outputs/phase5/python_deps python -B -u grassmann-flows/research/experiments/phase5d_boundary_channel/scripts/prefix_audit.py --full'

No model is loaded. A two-document smoke precedes verification of all
stored predictions, IDs and ROUGE-L. For each task and fit the diagonal
uses each original sequence with its own fitted length. Each of the 127
nonidentity cyclic shifts uses another document's length. Stop at the end
of the original sequence when the assigned length exceeds it. In a
bootstrap sample of 128 slots, recompute both roles and exclude only each
slot's self-pair; the 16,256 pairs are not independent observations.
The final build verifies the eight generation digests before using this
post hoc result and checks both component sums against archived totals.

The following are workstation commands. The identity test uses development
arrays only and writes to an isolated temporary directory, never to a result
table. A development PDF is explicitly labeled and cannot overwrite the
complete comparison. The final build checks the complete receipt set,
paired document order, hashes, loss sums and estimator signs, then compiles
and renders every page. It does not train.

    python3 -B research/experiments/phase5d_boundary_channel/scripts/test_closeout.py --offline
    python3 -B research/experiments/phase5d_boundary_channel/scripts/build.py

For a compact checkout the committed TeX tables suffice. Keep both
conference_phase5c and conference_phase5d directories adjacent. Use the
command in the latter README. No remote credentials are stored here.

Status under outputs/phase5d: ledger.jsonl (last entry per job), hourly.jsonl,
dispatch.log, logs/, finished.json (all locked evaluations verified by the
coordinator), closeout.log and published.json (only after remote verification).
Placing a hold file in this output directory prevents further admissions and
the local closeout. No other user's job is stopped. The hourly observer has
a 25-hour maximum; the one-shot local closeout has a 24-hour window. It
refuses changed branch state, a changed parent, non-empty staging area or
unrecognized target files. Only the specified local research branch and
a fixed artifact allowlist are eligible. No force push or venue submission.

Completion: the first automated closeout exited on an overfull line before
commit. The original closeout.log is preserved. The final build was run
manually with corrected tables and the extra CPU diagnostics. Use the Git
commit and remote branch tip, not the automatic published.json marker, as
the publication record. The 15 pages were rendered and visually checked,
including the two appendix interval tables. A second build from the compact
sources does not require the private evaluation files.
