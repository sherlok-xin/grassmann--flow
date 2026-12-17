# Post-lock work order, 17 December 2026

This is an extension **after** both primary test sets were seen, not a change
to the preregistered comparison. Parent: bc0dd72704554afa25265b2116c95acdd340f0f1.
The 26 entries of modern_test_lock.json remain immutable. Baseline ledger
33.923126595285204 GPU h (66 attempts including both failures). Stop new
admissions at 41.92 cumulative GPU h including live reservations. No third
teacher, sweep, selection on test or post-hoc change to clipping.

1. Reuse the independent Smol teacher adaptation qwen_teacher_s123. Compare
   Current vs Gate with student 42, 1M targets, T=1, lambda=1, original data,
   plan, optimizer, global clipping at 1, CUDA snapshots and selection (earliest
   dev minimum at 0/500k/end). Two training steps per arm for an isolated
   smoke, not an endpoint. Only the teacher changes relative to the original
   matched pair. Verify the two identities and lock both weights together
   before evaluation. Same NLL and 512-document decoding. Report Gate minus
   Current NLL and Current minus Gate ROUGE-L regardless of sign. Do not pool
   the extra pair as a fourth student or change the primary result.
2. Preserve the failed SAMSum teacher receipt, 801 NLL rows and first 376
   generations. Verify SHA-256, ordering and stop IDs. Diagnose end-token
   prediction on dev only (teacher forcing vs free decoding, cached vs
   uncached on a fixed prefix sample). Retain the original evaluation path
   and decoding parameters even if it fails to stop. Do not repair the
   teacher, truncate heuristically, or optimize generation from test results.
   Use a separate receipt for the recovered evaluation.
3. Run the fixed dev mechanism diagnostic from PROTOCOL.md. Descriptive,
   not a classifier or a new selection variable. Report the previously
   inspected paired document NLL bootstrap (2,000 resamples, seed 20261215,
   resample the same IDs across arms and seeds, recompute the token-weighted
   ratio). These intervals condition on checkpoints, not teacher uncertainty.
   Absolute nats and generation overlap remain primary. No threshold search.

Stop probe detail (before running): first four hash-ordered SAMSum dev
prompts, teacher greedy to 128 with and without KV cache. At the same
first 256 dev references as the mechanism audit, separate content and
response-end log loss under gold prefixes and compare teacher, start, CE,
Current and Gate (seed 42). Include Gate as a descriptive addition, not
as a change to the original three-state diagnostic. Do not select with it.

Exploratory extension, specified after primary test access but before
the dev diagnostic: measure the signed first-order change in log reference
probability under the extra **logit-space** descent direction at a common
prefix. At lambda 1 it is
`off * (1-a)^2 * dot(s_bar, s_bar-t_bar)`. Count strictly negative and
strictly positive positions, also report the denominator of active
positions and the average including zeros. No fitted predictor, thresholds,
hyperparameter choice or attribution to actual AdamW updates.
