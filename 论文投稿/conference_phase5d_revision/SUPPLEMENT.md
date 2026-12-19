# Supplement: paired distillation tests and historical controls

S1–S2 report the stop-marker study. S3–S4 give historical context and S5 separates matched update timings from charged GPU hours. Test scores use the original test splits. The intervention study followed inspection of the historical tests; new checkpoints were selected on development data before new test evaluation.

Regenerate with `python3 make_supplement.py` using the compact summaries in `evidence/`. This command checks the paired differences and renders the tables without running models. Rounding follows aggregation.

## S1. Paired changes under the output intervention

A positive NLL contrast favors the second method in a comparison such as CE minus KD. For a fixed method, the intervention gain is Original minus Row NLL. The shift in a method contrast is its Row value minus its Original value, paired **within** each student preparation. CE is shared, so the shift in CE minus KD equals the intervention gain for KD.

NLL SDs in S1 and S3 are sample standard deviations across paired adaptation seeds, not across base models or teachers. The marginal 95% intervals in this section come from `paired.csv`: 2,000 paired document bootstrap draws (seed 20261218) conditional on the selected checkpoints. Effects are averaged across available seeds within each document before resampling. NLL uses the resampled sum of loss divided by the resampled target count. ROUGE-L uses the mean over prompts. Intervals do not adjust for multiple comparisons; the script reads them rather than attempting to reconstruct them from SDs.

### SAMSum: test NLL differences (nats per response target)

| Contrast | 42 | 123 | 456 | Mean | SD | Document interval |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CE − KD, Original | -0.001628 | -0.001694 | -0.002843 | -0.002055 | 0.000683 | [-0.002941, -0.001149] |
| CE − KD, Row | +0.005496 | +0.005569 | +0.004463 | +0.005176 | 0.000619 | [+0.004362, +0.006086] |
| Gate − Current, Original | -0.001520 | -0.000873 | -0.001409 | -0.001267 | 0.000346 | [-0.002022, -0.000510] |
| Gate − Current, Row | +0.000666 | +0.002021 | +0.001703 | +0.001463 | 0.000708 | [+0.000800, +0.002115] |
| Shift in Gate − Current | +0.002186 | +0.002893 | +0.003112 | +0.002730 | 0.000484 | [+0.001977, +0.003489] |
| Intervention: KD | +0.007124 | +0.007263 | +0.007306 | +0.007231 | 0.000095 | [+0.006535, +0.007936] |
| Intervention: Gate | +0.002264 | +0.001550 | +0.002804 | +0.002206 | 0.000629 | [+0.001183, +0.003240] |
| Intervention: Current | +0.004451 | +0.004444 | +0.005916 | +0.004937 | 0.000848 | [+0.003934, +0.005992] |

### SmolTalk2: test NLL differences (nats per response target)

| Contrast | 42 | 123 | 456 | Mean | SD | Document interval |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| CE − KD, Original | -0.000623 | -0.000622 | -0.000730 | -0.000658 | 0.000062 | [-0.000973, -0.000345] |
| Gate − Current, Original | +0.001554 | +0.001675 | +0.001313 | +0.001514 | 0.000185 | [+0.001300, +0.001723] |
| Gate − Current, Row | +0.001999 | — | — | +0.001999 | — | [+0.001692, +0.002288] |
| Shift in Gate − Current | +0.000445 | — | — | +0.000445 | — | [+0.000151, +0.000732] |
| Intervention: Gate | +0.000016 | — | — | +0.000016 | — | [-0.000191, +0.000223] |
| Intervention: Current | +0.000461 | — | — | +0.000461 | — | [+0.000254, +0.000678] |

### Does a lower student NLL translate to higher ROUGE-L?

For each method, positive gain denotes **lower** NLL under Row; positive ΔR-L denotes **higher** student ROUGE-L under Row (Row minus Original). SmolTalk2 has only one matched intervention pair per selective objective and no ordinary KD continuation under Row. The one-seed shifts use the corresponding Original seed, never the three-seed mean.

| Task | Method | Pairs | NLL gain | ΔR-L | ΔR-L > 0 | R-L interval |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SAMSum | KD | 3 | +0.007231 | -0.000461 | 1/3 | [-0.003363, +0.002500] |
| SAMSum | Gate | 3 | +0.002206 | -0.001925 | 0/3 | [-0.004802, +0.000849] |
| SAMSum | Current | 3 | +0.004937 | -0.002460 | 0/3 | [-0.005271, +0.000469] |
| SmolTalk2 | Gate | 1 | +0.000016 | +0.001484 | 1/1 | [-0.001589, +0.004704] |
| SmolTalk2 | Current | 1 | +0.000461 | -0.004723 | 0/1 | [-0.007559, -0.002049] |

On SAMSum all three mean changes in student ROUGE-L are negative, with intervals spanning zero. On SmolTalk2 the interval for Current falls below zero for the single observed pair. Neither finding establishes the effect across new teacher fits.

## S2. Individual student checkpoints

The 35 entries in `students.csv` comprise 24 existing endpoints and 11 new continuations. For each task and seed, CE uses no teacher. Every student continuation starts from the same prepared checkpoint as its matched CE arm. Selection minimizes development NLL over the start, midpoint and end, retaining the earlier checkpoint in a tie. KD uses λ = 0.25, whereas Gate and Current use λ = 1. Comparing their intervention gains does not isolate the objective from the coefficient.

NLL includes the recorded final marker. Test NLL is the archived endpoint (`nll`), not the component rescore (`total`). The latter supports the two loss decompositions and can differ slightly from the endpoint through numerical rounding. The gain column is matched CE minus method NLL. R-L denotes greedy, stemmed ROUGE-L F1 on a 0–1 scale, with a 128-token cap. Do not pool these student panels with the 128 matched teacher prompts per task.

### SAMSum: 20,696 targets in 801 documents; 801 generation prompts

| Seed | Teacher | Method | Step | Dev NLL | Test NLL | Gain | R-L |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 42 | None | CE | 685 | 1.321123 | 1.328195 | — | 0.416465 |
| 42 | Original | KD | 685 | 1.321980 | 1.329823 | -0.001628 | 0.419425 |
| 42 | Original | Gate | 685 | 1.312982 | 1.320976 | +0.007218 | 0.418876 |
| 42 | Original | Current | 685 | 1.314577 | 1.322496 | +0.005698 | 0.421120 |
| 42 | Row | KD | 685 | 1.315037 | 1.322698 | +0.005496 | 0.420626 |
| 42 | Row | Gate | 685 | 1.311794 | 1.318712 | +0.009483 | 0.417965 |
| 42 | Row | Current | 685 | 1.310898 | 1.318046 | +0.010149 | 0.418574 |
| 123 | None | CE | 695 | 1.321117 | 1.324966 | — | 0.415489 |
| 123 | Original | KD | 695 | 1.322381 | 1.326659 | -0.001694 | 0.418432 |
| 123 | Original | Gate | 695 | 1.313342 | 1.317889 | +0.007077 | 0.421329 |
| 123 | Original | Current | 695 | 1.314674 | 1.318761 | +0.006204 | 0.420293 |
| 123 | Row | KD | 695 | 1.315229 | 1.319396 | +0.005569 | 0.417112 |
| 123 | Row | Gate | 695 | 1.312300 | 1.316338 | +0.008627 | 0.418640 |
| 123 | Row | Current | 695 | 1.310345 | 1.314318 | +0.010648 | 0.418595 |
| 456 | None | CE | 692 | 1.320508 | 1.320926 | — | 0.416277 |
| 456 | Original | KD | 692 | 1.322083 | 1.323769 | -0.002843 | 0.419420 |
| 456 | Original | Gate | 692 | 1.313702 | 1.316346 | +0.004579 | 0.419284 |
| 456 | Original | Current | 692 | 1.315081 | 1.317755 | +0.003171 | 0.422078 |
| 456 | Row | KD | 692 | 1.314481 | 1.316462 | +0.004463 | 0.418157 |
| 456 | Row | Gate | 692 | 1.312423 | 1.313542 | +0.007383 | 0.417109 |
| 456 | Row | Current | 692 | 1.309102 | 1.311840 | +0.009086 | 0.418941 |

### SmolTalk2: 143,395 targets in 3,322 documents; 512 generation prompts

| Seed | Teacher | Method | Step | Dev NLL | Test NLL | Gain | R-L |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| 42 | None | CE | 2942 | 0.543655 | 0.542182 | — | 0.642676 |
| 42 | Original | KD | 2942 | 0.544098 | 0.542805 | -0.000623 | 0.646846 |
| 42 | Original | Gate | 2942 | 0.539395 | 0.538692 | +0.003490 | 0.645559 |
| 42 | Original | Current | 2942 | 0.537767 | 0.537138 | +0.005044 | 0.652019 |
| 42 | Row | Gate | 2942 | 0.539331 | 0.538676 | +0.003506 | 0.647043 |
| 42 | Row | Current | 2942 | 0.537615 | 0.536677 | +0.005505 | 0.647295 |
| 123 | None | CE | 2944 | 0.542822 | 0.540003 | — | 0.642832 |
| 123 | Original | KD | 2944 | 0.543460 | 0.540625 | -0.000622 | 0.644112 |
| 123 | Original | Gate | 2944 | 0.538919 | 0.536190 | +0.003812 | 0.646437 |
| 123 | Original | Current | 2944 | 0.537377 | 0.534515 | +0.005488 | 0.649290 |
| 456 | None | CE | 2947 | 0.542247 | 0.542685 | — | 0.650548 |
| 456 | Original | KD | 2947 | 0.542898 | 0.543415 | -0.000730 | 0.649172 |
| 456 | Original | Gate | 2947 | 0.538245 | 0.538943 | +0.003742 | 0.651198 |
| 456 | Original | Current | 2947 | 0.536697 | 0.537630 | +0.005054 | 0.651827 |

## S3. Earlier comparisons with the unmodified output head

These summaries use `results_multiseed.csv`. CE, KD, Gate and Current repeat the same Original or no-teacher endpoints as S2 for comparison, **not** additional replications. The other methods were not tested with Row. The historical baselines used the same student test sets and generation panels as S2.

### Baselines across three paired starts

Independent uses a separate aligned CE trajectory to set the minimum target probability in the teacher distribution. The table reports mean student scores and paired NLL differences against CE. The final column averages recorded training hours per seed. Independent includes both stages for a single use. The earlier SmolTalk2 CE stage includes cache production; wall times also reflect differences in logging and machine load. See S5 for the matched timing comparison.

| Task | Arm | Test NLL | R-L | CE − arm | SD | Hours |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| SAMSum | CE | 1.324695 | 0.416077 | — | — | 0.41 |
| SAMSum | KD | 1.326750 | 0.419092 | -0.002055 | 0.000683 | 0.55 |
| SAMSum | DKD | 1.321669 | 0.419945 | +0.003027 | 0.001152 | 0.55 |
| SAMSum | Gate | 1.318404 | 0.419829 | +0.006292 | 0.001484 | 0.52 |
| SAMSum | Current | 1.319671 | 0.421163 | +0.005024 | 0.001625 | 0.53 |
| SmolTalk2 | CE | 0.541623 | 0.645352 | — | — | 3.04 |
| SmolTalk2 | KD | 0.542282 | 0.646710 | -0.000658 | 0.000062 | 3.38 |
| SmolTalk2 | DKD | 0.536961 | 0.650164 | +0.004663 | 0.000252 | 2.16 |
| SmolTalk2 | Gate | 0.537942 | 0.647732 | +0.003681 | 0.000169 | 2.18 |
| SmolTalk2 | Current | 0.536428 | 0.651045 | +0.005196 | 0.000253 | 2.15 |
| SmolTalk2 | Independent | 0.535980 | 0.649069 | +0.005643 | 0.000253 | 6.52 |
| SmolTalk2 | ATKD | 0.539698 | 0.650257 | +0.001926 | 0.000356 | 2.63 |

### Bounded development screens

Separate screens used student seed 42, temperature one and terminal development NLL at one quarter of the continuation budget. Each winner restarted from the prepared checkpoint for a full run, followed by seeds 123 and 456. The last column gives the selected full-run development NLL for seed 42 only. A dash indicates that the screen did not advance that arm. No test score entered the screen. Seed 42 contributes to both selection and the three-seed descriptions.

The first screen (`literature_selection.json`) used SmolTalk2 alone. The second (`smol_confirmation.json`, `samsum_confirmation.json`) selected separately on each task. These are token-level adaptations rather than reproductions of published benchmark scores.

| Screen | Task | Method | Short targets | λ = 0.25 | λ = 1 | Full dev |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| Earlier | SmolTalk2 | ATKD | 250,000 | 0.579496 | 0.592614 | 0.541252 |
| Earlier | SmolTalk2 | ToDi | 250,000 | 0.597299 | 0.630134 | — |
| Later | SAMSum | DKD | 36,000 | 1.362024 | 1.369497 | 1.315613 |
| Later | SAMSum | AEKT-NS | 36,000 | 1.362843 | 1.377122 | — |
| Later | SmolTalk2 | DKD | 250,000 | 0.577135 | 0.585441 | 0.538464 |
| Later | SmolTalk2 | AEKT-NS | 250,000 | 0.577468 | 0.589161 | — |

ATKD splits the batch by the median teacher uncertainty (one minus the probability of the observed token). The upper group, including ties, receives binary and conditional KL; the lower group receives conditional KL alone. Group means have weights 0.8 and 0.2. ToDi mixes forward and reverse contributions per vocabulary item, with a detached sigmoid of the teacher minus student log probability as the forward weight.

DKD gives unit weight to both the binary and the conditional KL. AEKT-NS omits serialization and adds an adaptive target term with coefficient 0.25. These binary splits use the **observed token at each position**, not a fixed stop ID. ATKD won the earlier screen and DKD won both later screens, all at λ = 0.25. The screens do not establish an optimal coefficient beyond the tested choices.

## S4. Single-start sensitivity checks on SmolTalk2

### Student seed 42: weighting and teacher exposure

Weighted CE retains only the online CE multiplier from Current. Its weights still require teacher scores and are recalculated on its own trajectory, not replayed from Current. Keep-mass uses the original teacher mass on alternatives even where the student assigns higher probability to the label. Extra adaptation continues fitting the teacher on the student continuation training partition. This changes data exposure, not just teacher NLL. None of these controls separates the designated output row.

| Method | Dev NLL | Test NLL | R-L |
| :--- | ---: | ---: | ---: |
| CE | 0.543655 | 0.542182 | 0.642676 |
| Weighted CE | 0.546438 | 0.544682 | 0.643466 |
| KD | 0.544098 | 0.542805 | 0.646846 |
| Current | 0.537767 | 0.537138 | 0.652019 |
| Keep-mass | 0.537515 | 0.536671 | 0.650339 |
| KD, extra adaptation | 0.544976 | 0.543519 | 0.644612 |
| Current, extra adaptation | 0.536745 | 0.536241 | 0.647733 |

Keep-mass reduced development NLL by 0.000252 relative to Current, below the 0.001 expansion requirement. Its test result remains exploratory.

### Holding the student start fixed and varying the teacher adaptation seed

A separate follow-up repeated Gate and Current at student seed 42 after the original test results were known. Teacher seed 42 is the original comparator, not a new pair. Teacher seed 123 is a second adaptation of the same base, not a fourth student preparation. Neither teacher uses Row. The student NLL contrast is Gate minus Current; the R-L contrast is Current minus Gate. Source: `teacher_pair.csv`.

| Teacher seed | Teacher dev | Gate test | Current test | NLL gap | R-L gap |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 42 | 0.677779 | 0.538692 | 0.537138 | +0.001554 | +0.006459 |
| 123 | 0.679330 | 0.538556 | 0.537017 | +0.001539 | +0.003118 |

## S5. Measured costs and optimization

### Original teacher: matched update timings

The earlier comparison in `timing.csv` used the same SmolTalk2 batches on one RTX 3090. Four warm-up updates preceded three blocks of four timed updates each. SD is across block means, not seeds. Timings include update logging and applicable cache I/O, but exclude startup, validation and checkpoint writes. Pure CE does not run a teacher or write a reference cache.

| Training path | s/update | SD | Targets/s | Peak GiB | × pure CE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Pure CE | 1.807 | 0.021 | 159.6 | 13.35 | 1.00 |
| KD | 2.382 | 0.037 | 121.1 | 16.63 | 1.32 |
| Current | 2.356 | 0.015 | 122.4 | 16.63 | 1.30 |
| Gate | 2.320 | 0.026 | 124.3 | 16.63 | 1.28 |
| ATKD | 2.898 | 0.034 | 99.5 | 16.63 | 1.60 |
| Reference production | 2.152 | 0.023 | 134.0 | 13.50 | 1.19 |
| Reference use | 2.383 | 0.024 | 121.1 | 16.63 | 1.32 |
| DKD | 2.368 | 0.031 | 121.8 | 16.63 | 1.31 |
| Independent, one use | 4.534 | — | 63.6 | 16.63 | 2.51 |
| Independent, three uses | 3.100 | — | 93.0 | 16.63 | 1.72 |

Independent cost per consumer equals the cost of using the reference plus the cost of producing it divided by the number of uses. The amortized case requires the same prepared student and batch plan; the three different seeds cannot share this cache. These are not inference timings or measurements of a Row student run.

### Output-intervention study: charged GPU hours

The follow-up ledger (`budget.csv`) counts elapsed time plus one second per attempt, including a failed smoke test. These hours exclude earlier preparation and training. They are not obtained by extrapolating the block timings.

| Activity | Attempts | GPU h |
| :--- | ---: | ---: |
| Smoke tests and retries | 2 | 0.02166 |
| Teacher fits and development checks | 2 | 0.14912 |
| Student probes | 3 | 0.04056 |
| SAMSum continuations | 9 | 5.09387 |
| SmolTalk2 continuations | 2 | 4.48254 |
| Teacher test evaluation | 2 | 1.17563 |
| Student test evaluation | 11 | 1.86527 |
| Earlier student rescoring | 6 | 0.79565 |
| Total | 37 | 13.62430 |

All 11 Row continuations selected the terminal checkpoint. All 12,100 updates were finite and triggered global norm clipping at one (`CLIP_SATURATION_WARNING`). Finite values do not rule out an optimization effect. No clipping-threshold comparison is available.
