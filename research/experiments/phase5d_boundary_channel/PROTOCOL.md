# One boundary channel, fixed content logits — 18 December 2026

Parent a0e765c3ee7532d5aeacb5ee2b573e6e433f14dd, branch research/phase5c-selective-supervision.
Follow-up after test exposure. Not a blind replication. At registration:
the 5C student tests and teacher123 pair are known; the SAMSum teacher
capped on 801/801. On the first 256 dev documents per task the original
teacher has lower content loss but higher total loss than CE-42; the
marker is never its top prediction there. An exploratory check of the
last 336 base vocabulary rows found at least 94 copies of ID 151645 in
the 1.7B model, including 151644. Nothing below can change the original
teacher, student selection, or these historical results.

## Hypotheses and order

1. Audit all BF16 output rows in both pinned bases, the actual tied,
   bias-free 1.7B model after adapter reload, and equality to a smaller ID.
   A class of K identical rows bounds marker probability by 1/K. A
   smaller tied ID prevents greedy choice of this particular marker,
   not the separate native stop. Verify tokens, masks, ID order and each
   file digest. Preserve the distinction between a teacher with frozen
   output and full student fine-tuning.
2. For both tasks fit two additive modifications to **only** output 151645
   at all prefixes. Use the first 2,048 rows of that task's fixed preparation
   TRAIN file, already available to the original adapter. No control, dev
   or test training. No optimizer search. Offset: one unpenalized scalar
   minimizing binary log loss. Row: an intercept plus a linear function of
   the final hidden state divided by training RMS vector norm. Minimize
   mean binary log loss with the original marker-vs-rest log odds as
   offset and penalty 0.5 * 1e-5 * ||w||^2, intercept unpenalized. Initialize
   from scalar, L-BFGS with strong Wolfe search, at most 100 iterations.
   Fixed alternatives, not a search. Include a zero-fit output control:
   swap logits of native 151643 and 151645. This does not change the set
   of stop IDs or any other logits; it is not native-EOS retraining.
3. Evaluate full dev for all four teachers under gold prefixes. Compare
   original, swap, scalar, row with matched masks. Decompose total nats
   into content-position contribution and final-marker contribution,
   and separately binary marker hazard plus conditional non-marker NLL.
   These are *different* decompositions. Expect the row to improve
   total teacher NLL and stopping without improving the conditional
   vocabulary. It may still change non-final NLL via the normalizer.
   H1: opposite ordering of original teacher and CE by total vs
   non-final NLL on both tasks. H2: row beats scalar and original on
   total NLL. Always report negatives, including swap.
4. Use the row, never the best test alternative, for downstream KD **only**
   if dev total NLL improves on original by >=0.02 and marker top-1
   accuracy at gold ends reaches 50% on that task. Finite losses,
   held-out original reconstruction within 5e-4 and exact non-marker
   preservation are required. No other fit if this fails. Gate is
   independent per task. Commit both dev decisions before students.
   Use the unchanged 5C starts, prompts, plans, target counts, temperature 1,
   optimizer, BF16 and clip=1. SAMSum: KD at 0.25, Gate/Current at 1,
   seeds 42,123,456, 144k targets. Optional Smol Gate/Current seed 42
   pair at 1, 1M targets, only if both full runs and evaluations fit
   together. Smoke before training. Never mix this sensitivity pair
   with student replications. Keep earliest strict dev minimum across
   start, half, end. Lock every student before *any* new test access.
5. Test all four teachers and reproduce original CE/KD/Gate/Current
   NLL components across seeds on both test sets. Primary student contrast:
   Gate minus Current NLL with row versus the same difference with
   original. Also report KD versus CE and each method versus its own
   original. H3: ordinary KD benefits more from the row than Gate or
   Current, which already veto a weak teacher on a confident token.
   Report the interaction regardless of direction. No change of clipping
   or further fitting. Greedy student generation as in 5C. For teachers,
   a separate common diagnostic on the first 128 hash-ordered test
   prompts per task per variant, 128-token cap, same two stop IDs.
   Do not pool with the historical SAMSum 801. Report truncation,
   empty, length, ROUGE-L, paired document intervals (2,000 shared
   resamples, seed 20261218), individual seed effects and sample SD.
   No teaching on generated summaries. No claim of human preference.

## Resources and stop

Read-only parent ledger, 75 attempts, 39.777550351685946 GPU h. Separate
5D receipts, charge wall time + 1s per process, including smoke, failures,
training, evaluation, calibration and waits within an allocated child.
Admission cap 19.95 GPU h; training including fits and smoke <=11.95;
>=8 h reserved for evaluation/recovery. Simultaneous reservations count
in full. Only idle, healthy 197 cards 0/1/2. Prioritize both teacher
paired audits and the SAMSum matrix. If short, omit optional Smol students
first. If capacity is insufficient, document missing tests, do not infer
them. No paid compute, third task, broad sweep or submission. Conclude
after this intervention and its fixed student contrasts, not after a
desired sign. Post-lock operational fixes get separate receipts.
