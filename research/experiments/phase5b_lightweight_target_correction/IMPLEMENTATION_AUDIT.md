# Implementation audit

The Phase 5B protocol was committed before GPU work at 5828f81. Core CPU projection/stop-gradient/weighted-objective checks pass; maximum toy gradient difference is 4.77e-7. These are mathematical checks, not whole-model evidence.

Actual Qwen eight-step replay on GPU 0 did not establish strict old/current equivalence. First-batch scalar loss, CE, KD and beta agree, but parameter gradient norm differs by 0.0057068 and subsequent updates diverge. Maximum eight-step scalar loss difference is 0.00367269. Both runs configure attention dropout 0 and have no Dropout modules. This evidence does not identify whether CUDA/SDPA numerical nondeterminism or an implementation execution-path difference dominates. It does establish that old seed42 must not be counted as a verified fast-current result under the preregistered reuse rule. All three new current seeds will be trained if the cap permits. No claim of exact trajectory equivalence is made.

A startup-only failed cost invocation imported a newly created local queue.py instead of Python's standard-library queue. It failed during torch import before any GPU allocation or budget entry. The dispatcher was renamed modern_queue.py; the original error log is preserved. This did not change training hyperparameters, data or loss. Existing completed audits are read without replay; the unstarted cost probe is resumed under the same intended configuration.

Every-step CPU parameter copies and update-norm computation are retained. Additional timings do not consume RNG. New and legacy-current audits hash valid logits, per-token losses and beta, full preclip gradients, full updated parameters and CPU/CUDA RNG for each of eight real AdamW steps. Raw artifacts remain in outputs/phase5b.
