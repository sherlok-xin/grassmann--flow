# Phase 5 completion schedule — 2026-11-29

Snapshot: 2026-11-29T14:20:30+08:00. This is a live completion schedule, not a finished research report.

WT2 seed42 screening/full baselines, priority and secondary controls, real AdamW forks and the bounded online-search B run have completed. TinyStories seed42 CE/KD/A full pilots have completed. Qwen teacher/S0 preparation, the bounded screen, all three student seeds of CE/KD/W-Clip/A, and the two selected comparisons with the second teacher have completed. All completed formal endpoints so far are development-selected; new test evaluation remains pending.

| Remaining work at handoff | Formal runs | Execution | Estimate |
|---|---:|---|---|
| Frozen WT2 seeds123/456, CE/KD/W-Clip | 6 (one already running at handoff) | four GPU lanes, existing child adopted | 1–1.5 elapsed hours |
| Qwen seed42 current-reference, batch-mean-beta, tail-identity permutation | 3 | GPU0/1/2 after WT2, each requires its smoke | 4–6 elapsed hours after availability |
| Disposable validation of these control paths | 4 short smokes | CE scalar cache plus current/mean/permuted | minutes of GPU compute, additional loading time |
| Frozen-checkpoint test NLL and ROUGE-L | evaluation only | pending explicit checkpoint lock; parallel evaluation next | measure first evaluation before a precise forecast |
| Mechanism/statistical analysis and manuscript_v3 reconstruction | no training | after final results | separate from GPU completion |

Current GPU lanes: GPU0 preserves seed123 CE, then seed456 W-Clip and the Qwen permutation control. GPU1 runs both KD confirmations then the current-reference control. GPU2 runs seed123 W-Clip then the scalar-cache smoke and mean-beta control. GPU3 runs seed456 CE only because its historical clock is slow. On the live check all four cards ran our jobs; GPU3 reached about 570 MHz, below the other cards. No clock or power setting was changed.

Expected remaining training wall time is approximately 5–7 hours with continued exclusive availability of these idle cards. This is not a guarantee: new competing jobs, NFS latency, slow clocks or failed smoke can delay it. It does not include final test evaluation or manuscript writing. The hourly read-only monitor remains active; the completion dispatcher notices its own task completions promptly and still waits hourly when another user's workload occupies a target GPU.

Charged completed/failed allocations plus bootstrap: 123.111659 GPUh, excluding the growing elapsed time of active jobs. The hard ceiling remains 230 GPUh. The original six WT2 confirmations reserve at most 12 GPUh total; the four new control smokes reserve at most 2 GPUh and the three modern controls at most 24 GPUh. Actual modern full runs took about 3.2–3.6 GPUh each; all unused reservations are released on completion. No extra parameter search or new method is authorized by this scheduling change.

The three modern controls are the priority (a)/(c)/(e) comparisons already requested in the Phase5 prompt, now applied to the domain where A passed its development promotion rule. They use the exact selected A S0/teacher/lr/lambda/temperature/order/1M targets/clip and existing independent CE cache. This is a post-primary-development mechanism extension, explicitly exploratory at seed42; it is not described as preregistered before the primary results. Protocol and runner hashes are fixed in `PARALLEL_COMPLETION_PROTOCOL.json` at commit `eaefd1527bb1939bb1631dbf4494f0ac5ffd1534`, before any new control endpoint or test access.

The first scalar-cache smoke and dependent controls must complete before their corresponding full arms. Failure stops the affected lane; there is no automatic retry, parameter adjustment or overwrite. The only stopped process was the verified CPU-only sequential supervisor (PID3254); the active training child (PID11319) was preserved. Receipts and live job states are under `outputs/phase5/parallel_handoff_20261129.json` and `parallel_completion_status.json`.
