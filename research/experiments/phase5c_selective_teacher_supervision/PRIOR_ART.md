# Primary-source and implementation check

The new comparisons share teacher-forced prefixes, full vocabulary, T=1, the response mask and the valid-target denominator. None is claimed to reproduce a published score.

| Source | Implementation decision and boundary |
|---|---|
| [DKD, CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/papers/Zhao_Decoupled_Knowledge_Distillation_CVPR_2022_paper.pdf), [author code](https://github.com/megvii-research/mdistiller/blob/master/mdistiller/distillers/DKD.py) | Binary plus normalized non-target KL. We use unit inner coefficients to match the decoupled part of AEKT-NS, not a claim that all published DKD ratios or temperatures are covered. |
| [AEKT](https://arxiv.org/abs/2409.01679), Eqs. 16–17, Table C.3 and Appendix D | Explicit no-serialization ablation. The paper's pseudocode and unit/unit/0.25 setting anchor the implementation. No separate executable author release verified. `selective.py` uses `1-exp2(1-t_y/sg(s_y))` multiplying the live log ratio. Only the multiplier saturates numerically above ratio 200. Inner loss and outer multiplier are distinct. |
| [ATKD](https://aclanthology.org/2024.acl-long.587/), [author implementation](https://github.com/WHU-ZQH/ATKD/blob/71802dc4ca7b6d911af6922df65dfe586db81b00/distill/distill_trainer.py) | Prior task screen. Batch-median difficulty with separate group means; the extra teacher pass used to partition the optimizer batch is included in the timed path. |
| [ToDi](https://aclanthology.org/2025.emnlp-main.409/), [author implementation](https://github.com/jungseongryong/ToDi/blob/1d1dd9efbdbeeae281130b184f29fde2aaf79cff/code/criterions/various_divergence.py) | Prior task screen. Vocabulary-dependent detached sigmoid weights interpolate forward and reverse terms. No new training. |
| [CaRE-KD](https://arxiv.org/html/2609.36734v1) | Adaptive direction of divergence and separately defined Revival. Paper describes supplementary code; independently executable public release not verified. Neither the teacher-forcing divergence variant nor Revival was run. |
| [Bernoulli OPD](https://arxiv.org/abs/2611.02093) | Student-generated rollouts change the prefix distribution. Discussion only. |
| [SAMSum](https://aclanthology.org/D19-5409/) | Original author archive, not mirror-derived splits. See `samsum_data.json`. |

The historical sources for the two Qwen sizes, LoRA, AdamW, ROUGE, SmolTalk2 and older language-model controls are listed in `论文投稿/conference_phase5b/CITATION_AUDIT.md`. For exact coefficients inspect `scripts/selective.py` and the inherited `phase5b_lightweight_target_correction/scripts/core.py`. No claim of priority or of superiority over untested implementations follows from this comparison.
