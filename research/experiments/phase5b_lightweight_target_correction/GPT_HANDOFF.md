# Phase 5B live handoff

Status RUNNING. Do not restart or duplicate jobs. The authoritative live ledger is outputs/phase5b/accounting.json; queue_status.json is a compact stage snapshot. The old current seed42 is NOT accepted for reuse. Three new current seeds are scheduled. Logging equivalence passed with every-step CUDA snapshots; automatic SDPA remains the formal backend.

PROTOCOL.json bounds the finite matrix and total 40 GPUh. Run modern_queue.py is already active on 197, and local_finalize.py is already active on the local workstation. Do not start either a second time. The optional teacher stage must restore the saved adapter and use continuation TRAIN only; no dev/test adaptation. Test is blocked until all selections are locked. Any STOPPED.json must be inspected; do not silently retry, tune or call the project complete.

After successful completion, summarize.py overwrites progress reports with actual final statistics, writes the Chinese summary and one-page storyline, and the local watcher publishes compact artifacts. Publication receipt: outputs/phase5b/local_finalize_status.json. Stop after Phase 5B; no Phase 6, manuscript edits or automatic submission. Preserve WT2 and TinyStories failures and the clipping warning.
