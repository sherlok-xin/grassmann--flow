# Phase 5 — completed training, development evidence only

Status as of 2026-11-30: all scheduled training, confirmation, priority controls and actual AdamW forks are complete. The last run ended on 2026-11-29 at 18:56:36 Asia/Shanghai. No Phase5 training allocation is running. The final parallel batch contains six WT2 confirmations, three modern controls and four execution smokes, all complete. TRAINING_COMPLETION_AUDIT.json verifies their frozen configurations and the exact matching identity of the three modern controls. It checks checkpoint presence, not fresh hashes of every large checkpoint. Final test NLL, ROUGE-L and manuscript_v3 reconstruction remain incomplete. No new training was launched for this summary.

The ledger records 115 completed GPU allocations and one historical failed fork smoke, whose isolated retry completed. There are 112 completed training/resource summaries and three completed analysis/control summaries. These counts include screens and smokes and are not independent confirmatory experiment counts. All completed training summaries report nonfinite fraction zero. Actual charged GPU time including bootstrap, failures, teachers, references and discarded forks is 138.09957188724323 hours, below the 230-hour ceiling.

## Paired cross-domain development results

Gain is selected CE dev NLL minus selected method dev NLL. Reported SD is the sample SD of paired gains across the three student preparation seeds. Seed42 participated in exploration and method/configuration selection. TinyStories has only the Phase5 seed42 pilot; historical seeds under older protocols are not pooled here.

| Domain/method | Seeds | Mean gain vs CE | Sample SD | Sign consistency |
|---|---:|---:|---:|---|
| WT2 ordinary KD | 3 | +0.142578402 | 0.005563326 | 3/3 positive |
| WT2 W-Clip | 3 | +0.139195329 | 0.007246302 | 3/3 positive |
| TinyStories ordinary KD | 1 | -0.007561602 | not applicable | single-seed negative |
| TinyStories A | 1 | -0.047013316 | not applicable | single-seed negative |
| Qwen ordinary KD | 3 | -0.000577233 | 0.000116612 | 3/3 negative |
| Qwen A | 3 | +0.005998875 | 0.000204550 | 3/3 positive |
| Qwen W-Clip | 3 | -0.009017595 | 0.000165575 | 3/3 negative |

Every seed, selected step and final trained endpoint is in results_multiseed_dev.csv; aggregates are in results_multiseed_dev_stats.csv. These are development outcomes, not test estimates or statistically independent teacher replications.

WT2 CE selects S0 in all three seeds. Ordinary KD improves it reproducibly; the reference trajectory therefore does not demonstrate improving held-out CE likelihood. Seed42 A=4.239476971 is weaker than tuned KD=4.203910217. Mean-beta=4.196960066, fixed effective lambda=4.201846746 and its constant-scale counterpart=4.198203391 all outperform A. The approximate total-GPUh-matched longer KD reaches 4.177592375. Neither independent reference necessity nor token-specific A superiority is supported on WT2. The selected W-Clip component is not a reproduction of the full CUD system.

TinyStories full CE=1.337455255 and tuned KD=1.345016857, with zero clipping for both. A finishes at 1.402115848 and selects S0=1.384468572, with clip fraction 0.553974844. It fails to improve on tuned CE in this complete pilot. No coefficients or clipping thresholds were changed to recover a favorable outcome.

## Modern gains and the key new mechanism result

Qwen CE has real development headroom: seed42 improves from S0=0.600764408 to 0.543654758. The fixed task, response masks and common 1M continuation budget are unchanged. A uses lambda1/T1; tuned KD uses lambda0.25/T1; the selected W-Clip component uses lambda1/T1, all at lr5e-6. A beats CE in all three preparations by 0.006233309/0.005856733/0.005906582. Its paired gain over KD is 0.006576107 on average (sample SD0.000092417). The second teacher adaptation gives A=0.537219938 and KD=0.544130911 for the same student seed42, consistent with the primary direction. Shared pretrained bases and the reused student prevent treating this as new independent student replication; see teacher_repeat_dev.csv.

| Qwen seed42 arm | Selected dev NLL | Final trained dev NLL | Selected step |
|---|---:|---:|---:|
| CE | 0.543654758 | 0.543654758 | 2942 |
| Ordinary KD | 0.544097599 | 0.544097599 | 2942 |
| Independent CE reference A | 0.537421449 | 0.537421449 | 2942 |
| Current-student reference | 0.537818271 | 0.537818271 | 2942 |
| Batch-mean beta | 0.549377825 | 0.549377825 | 2942 |
| Non-target identity permutation | 0.600764408 | 0.678713358 | 0 |

A is only 0.0003968219103731574 better than the current-student reference in this single-seed comparison. This is not a formal equivalence or significance test, but it does not support a strong necessity claim for the extra independent CE trajectory. The observed one-use allocation is 6.411678 GPUh for A plus its full CE reference versus 3.687943 GPUh for the current-student control. Those measured costs are not a strict cross-device compute-matched causal comparison; reference reuse may amortize cost but does not make it intrinsically free.

Batch averaging is worse here, so token allocation affects this modern pilot and a global reduction in KD strength is insufficient to explain all of A's benefit. Permuting non-target identities preserves target mass and the probability multiset but does not preserve gradient/update norms; its failure demonstrates sensitivity to this intervention, not a unique causal teacher-structure mechanism. These three controls were fixed after primary development outcomes, at the exact A configuration and before their own outcomes or test access. They are seed42 exploratory mechanism comparisons, not a three-seed mechanism confirmation.

All modern full student arms retain CLIP_SATURATION_WARNING (clip fraction1.0), with finite gradients. Mean preclip norms for A/current/mean/permutation are 13.8421/13.8249/13.9432/17.2646. The adapted teacher dev NLLs (0.677778663/0.679330229) are worse than S0 values near0.60. Teacher LoRA versus student full-parameter adaptation, model size and preparation history are not matched. The results establish neither clipping as the cause nor harm from generally stronger teachers, universal modern KD failure, or improved instruction/generation ability.

## Actual optimizer forks and B

The 36 CE/KD/A cells cover three states and H1/8/32/128 of one seed42 A trajectory. A has positive incremental gain over the corresponding CE fork in 0/3 states at H1, 0/3 at H8, 1/3 at H32 and 2/3 at H128. Ordinary KD has 1/3,1/3,1/3,2/3 respectively. These are correlated states, not independent seeds. Short-horizon signs depend on the starting state and horizon and cannot stand in for the endpoint against a complete S0-to-CE trajectory.

At the early state, raw gradient cosine changes from -0.008739 with two control chunks to +0.013801/+0.055827 with16/64. Actual-AdamW second-order finite differences have small local FP32 H1 error on these probes, but this is not a confirmed long-horizon predictor. Compact raw measurements and fork_horizon_summary.csv preserve the denominators and signs.

B selects dev NLL4.247119279, weaker than tuned KD4.203910217. It is the same algorithm as the budget-matched online-search comparator; its checkpoint-selection frequency also differs from the epoch schedule. Twelve action selections discard192 updates, all charged. It supports analysis of online choices, not a novel-controller success claim.

## Claims and remaining work

The target projection is gradient-equivalent to adaptive CE/KD mixing, not a student-generalization guarantee or a standalone new theorem. The defensible development findings are domain-dependent transfer, a reproducible modern target-correction gain, and distinct consequences of token allocation and vocabulary-identity perturbations. The stronger claim that an independent improving CE trajectory supplies necessary information unavailable from the current student must be downgraded. Grassmann/Pluecker-specific claims remain deleted.

Next, freeze the development-selected checkpoint hashes and run final held-out NLL and the fixed ROUGE-L evaluation. Do not tune methods using those scores. Only after those results and the mechanism/cost analysis should manuscript_v3 be reconstructed and audited. The existing draft remains explicitly incomplete. SUMMARY_20261130.md is the Chinese reporting summary; historical manuscripts and research/final_evidence were not edited.
