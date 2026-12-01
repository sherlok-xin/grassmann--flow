# One-page conference storyline (evidence-bounded, not manuscript text)

Question: Can a current-student one-sided correction retain useful supervised distillation signals without the cost of an independent CE reference?

Construction: Clamp teacher gold mass below by detached current-student gold mass; preserve conditional non-target teacher probabilities. Use the same training forward. Explicitly disclose equivalence to adaptive CE/KD weighting and prior adaptive target/non-target work. The gold-logit property is local, not a generalization guarantee.

Experimental backbone: Frozen Qwen3-1.7B to 0.6B supervised summary adaptation; paired S0 for three student seeds; reuse tuned CE/KD/A; directly screen ATKD/ToDi on the actual task; compare matched teacher-dependent weighted CE at seed42. Lock dev-selected checkpoints before all test NLL and fixed ROUGE-L evaluations.

Observed result: current test gain vs CE +0.005196 ± 0.000253; positive 3/3; gain vs selected literature +0.003270 ± 0.000185; gain vs weighted CE +0.007544 (one seed). Preserve negative or mixed signs. Do not promote a method-success narrative if the controlled comparison fails. Tables: results_multiseed/results_stats; paired_current_comparisons; cost_same_gpu/optimization_audit; paired_document_bootstrap.

Cost: same-GPU steady update ratio current/(A+reference) 0.5615; report full-run allocated costs separately. References are not free, and weighted CE still calls the teacher.

Boundaries: teacher weaker in dev NLL; shared teacher and pretrained student; saturated clipping; finite baseline grid; synthetic-reference ROUGE; seed42 development exposure; one-seed weighted-CE mechanism check. WT2 and TinyStories failures delimit scope. No Grassmann-specific or universal KD claim, no independent-reference indispensability, no novelty by exclusion, and no short-horizon-to-final-performance inference.
