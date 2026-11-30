# Phase 5B provenance (in progress)

Baseline: cdb90fbf266af296e505b3d1ec47f625f5d79f9b, branch research/phase5-ce-reference. Frozen protocol commit: 5828f81; executable audit probes: b417539. The pre-existing .gitignore, docs/project_memory.md, docs/experiment_journal.md, Phase 5 prompt and ARR-response draft modifications were retained and excluded from commits.

Training and GPU evaluation run only on 10.42.0.197 through the local exec_grassmann.sh wrapper. All new raw artifacts are isolated in outputs/phase5b; all compact deliverables are isolated here. Existing S0, teacher adapters, token manifests, old endpoints, frozen evidence and submission sources are read-only inputs. No datasets/ or checkpoints/ content is edited.

Every new allocation has an atomic wall-GPU ledger entry in outputs/phase5b/accounting.json, including failed GPU runs, numerical replay, cost probes, screens and final evaluation. Reservations cap allocatable work at 39.8 GPUh, below the 40 GPUh limit. Twelve GPUh are reserved from training for final evaluation. Stage 0 failed before GPU initialization because a dispatcher shadowed the standard-library queue module; that error is preserved separately and fixed by renaming the dispatcher. No GPU time was consumed by that import failure.

Existing current seed42 was not accepted as numerically equivalent; the exact multi-step comparison is in equivalence_audit.json and the interpretation is in IMPLEMENTATION_AUDIT.md. A new seed42 current run is required. No endpoint from the new training has been observed at this writing. No test data has been accessed. Test is guarded by a development-selection checkpoint hash lock.

Git operations occur only in the local checkout. The finite local completion watcher stages only compact files in this directory after successful core and evaluation completion, checks the research branch and an empty pre-existing index, and uses a normal non-force push to personal. Large logs, checkpoints, datasets and generation text are never staged. Runtime state and publication status remain under outputs/phase5b.
