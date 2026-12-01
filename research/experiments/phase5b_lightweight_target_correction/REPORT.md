# Phase 5B final report

Status: COMPLETE. Core training and locked final evaluation completed. Total new allocation cost 30.423397 GPUh / 40. Teacher extension status: TEACHER_AND_PAIRED_STUDENTS_COMPLETE. No Phase 6, manuscript edits, or submission. Historical Phase 5 costs are disclosed separately, not charged twice.

## Protocol and selection

Baseline cdb90fbf266af296e505b3d1ec47f625f5d79f9b. PROTOCOL.json was frozen before new training. Same S0, split hashes, per-seed order, 1M response targets, lr=5e-6, T=1, AdamW, clip=1, and S0-inclusive dev checkpoint selection. Four directly-on-Qwen 250k-target screens selected atkd lambda=0.25 by final dev NLL. This finite baseline grid is not exhaustive tuning. Current and weighted CE use lambda=1. Tuned ordinary KD remains the Phase 5 lambda=0.25 baseline. Final test did not select any configuration/checkpoint.

Seed-42 old-current reuse permitted: False. See equivalence_audit.json for exact multi-step checks; no inference from zero dropout alone. New-seed replication retains independent student S0 preparation but shares pretrained base, data and teacher, so it does not measure independent teacher uncertainty.

## Results

Positive NLL gain means lower NLL than matched CE. ± denotes sample SD across three student seeds. ROUGE-L is F1 on [0,1]. Seed 42 participates in development selection; three-seed estimates include that exploratory seed. Weighted CE has one seed only.

| Method | Dev gain vs CE | Test gain vs CE | ROUGE-L gain vs CE |
|---|---|---|---|
| kd | -0.000577 ± 0.000117; positive 0/3 | -0.000658 ± 0.000062; positive 0/3 | +0.001358 ± 0.002774; positive 2/3 |
| A | +0.005999 ± 0.000205; positive 3/3 | +0.005643 ± 0.000253; positive 3/3 | +0.003717 ± 0.004367; positive 2/3 |
| current | +0.005628 ± 0.000231; positive 3/3 | +0.005196 ± 0.000253; positive 3/3 | +0.005693 ± 0.004086; positive 3/3 |
| literature | +0.002310 ± 0.000179; positive 3/3 | +0.001926 ± 0.000356; positive 3/3 | +0.004905 ± 0.003121; positive 3/3 |
| weighted_ce | -0.002783 (single seed); positive 0/1 | -0.002500 (single seed); positive 0/1 | +0.000789 (single seed); positive 1/1 |

Current minus independent-reference A test-NLL benefit (NLL_A−NLL_current): -0.000448 ± 0.000084, positive 0/3. This is not a formal equivalence test.

Current minus selected literature test-NLL benefit (NLL_literature−NLL_current): +0.003270 ± 0.000185, positive 3/3. Current minus weighted-CE benefit: +0.007544, seed 42 only. These are observed comparisons, not an equivalence margin or proof of a general mechanism. Inspect results_multiseed.csv and paired_current_comparisons.csv for individual values. Generation bootstrap intervals resample the same 512 documents within each seed and are distinct from variation across training seeds.

## Costs and optimization

The same-GPU 16-update benchmark, identical every-step logging, measures steady current 2.6328 s/update versus A+independent CE 4.6888 s/update (current ratio 0.5615). This is a short steady-state microbenchmark, not a matched full-run wall-time claim. Both A stages are charged once; amortized reference reuse is a different costing scenario. Parameter snapshot and update-norm seconds are explicitly exported. All new formal runs use CUDA snapshots after exact deterministic logging-equivalence validation; every-step frequency is unchanged. Historical baselines used CPU snapshots. New run wall-time includes loading, validation and checkpoints. There is no extra current reference forward.

CLIP_SATURATION_WARNING remains attached to saturated arms. Finite gradients do not eliminate optimization confounding. Parameter gradient norms and actual AdamW update norms are recorded. Weighted CE still requires teacher inference. The adapted teacher has worse dev likelihood than the student; size, adaptation history and quality are not causally isolated. Optional teacher status: TEACHER_AND_PAIRED_STUDENTS_COMPLETE; exact budget gate and development result are in teacher_extension.json. Any adapted-teacher pair is seed42 only and changes training history/data exposure as well as likelihood; it is not a pure NLL intervention. Additional endpoints, if any, appear separately in results_multiseed.csv.

## Scientific interpretation boundaries

The target constraint is a forward KL(q||t) projection and is gradient-equivalent to adaptive CE/KD weighting at T=1. Its gold-logit derivative does not oppose CE at fixed logits, but that is not a no-degradation theorem for parameters, AdamW or test performance. The current-versus-A comparison does not establish independent-reference necessity. Current versus weighted CE is a one-seed check of retaining teacher non-target structure, not proof of a universal dark-knowledge mechanism. ATKD, AEKT, NKD and ToDi already cover related adaptive/target/non-target ideas; no first-of-kind claim is made.

Preserved Phase 5 boundaries: WT2 A failed to beat tuned KD; TinyStories A failed in its seed-42 pilot; B was a finite online-search control, not a successful new controller. Protocols are not pooled. ROUGE-L measures overlap with synthetic summaries, not factual reliability or broad instruction ability. A short screening endpoint is never substituted for the full CE comparator.

## Completion verification and optional-teacher outcome

Verified on 2026-12-01: the queue completed at 09:50:03 Asia/Shanghai. All 52 charged allocations are COMPLETE, with no recorded failed or running GPU allocation. This count includes smokes and evaluation, not 52 independent experiments. There were 14 new formal training/screen runs: four 250k screens, three full current runs, three full selected-ATKD runs, one weighted-CE run, one teacher continuation and two new-teacher student runs. All 18 locked endpoint summaries match their checkpoint checksums and report 3322 NLL documents and 512 generations. Live server inspection found no Phase 5B process and all four GPUs idle. No further training was launched.

The optional teacher continuation improved dev NLL from 0.677779 to 0.640548 but remained weaker than the CE student. With that teacher, seed42 ordinary KD had test gain −0.001337 relative to CE, while current had +0.005941. The corresponding original-teacher gains were −0.000623 and +0.005044. Thus this one-seed teacher adaptation did not rescue ordinary KD; current retained improvement. It changes teacher training history and data exposure, and is not a pure teacher-NLL intervention or a replicated general teacher-quality claim.

Current improved test NLL relative to ATKD in all three seeds, but its ROUGE-L difference relative to ATKD was positive in only 1/3. Its ROUGE-L difference relative to CE was positive in 3/3. Do not conflate NLL superiority with consistent generation superiority over the selected modern baseline.

The initial local publication watcher was no longer running and left a stale WAITING receipt after server completion. Final Git publication was therefore resumed locally following this verification; this publication interruption did not interrupt training or evaluation.
