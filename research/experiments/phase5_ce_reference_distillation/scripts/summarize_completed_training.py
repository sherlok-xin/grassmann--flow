"""Audit completed Phase5 artifacts and summarize development evidence only.

No model loading, test predictions, checkpoint selection or training.
"""
import csv
from collections import Counter
from datetime import datetime
import json
import math
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[4]
PHASE = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / 'outputs/phase5'


def read(path):
    return json.loads(path.read_text())


def write_csv(name, rows):
    with (PHASE / name).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def main():
    summaries = {}
    for family in ['runs', 'modern_runs']:
        for path in (OUTPUT / family).glob('*/summary.json'):
            s = read(path)
            assert s['status'] == 'COMPLETE', path
            assert math.isfinite(s['selected_dev_nll']), path
            assert s['nonfinite_fraction'] == 0, path
            selection = path.parent / 'selection.json'
            if selection.exists():
                assert abs(min(r['dev_nll'] for r in read(selection))-s['selected_dev_nll']) < 1e-10, path
            if s.get('selected_sha256'):
                assert (path.parent / 'best.pt').stat().st_size > 0, path
            summaries[path.parent.name] = s
    account = read(OUTPUT / 'accounting.json')
    assert not any(r['status'] == 'RUNNING' for r in account['runs'].values())
    for prefix, methods, field in [
        ('wt2', ['ce','kd','wclip'], 'expected_student_sha256'),
        ('qwen', ['ce','kd','reference','literature'], 'S0_sha256'),
    ]:
        hashes = []
        for seed in [42,123,456]:
            values = [summaries[f'{prefix}_s{seed}_full_{m}']['config']['identity'][field] for m in methods]
            assert len(set(values)) == 1, (prefix, seed)
            hashes.append(values[0])
        assert len(set(hashes)) == 3, prefix
    plan = read(PHASE / 'PARALLEL_COMPLETION_PROTOCOL.json')
    checks = []
    for lane in plan['lanes']:
        for job in lane['jobs']:
            s = summaries[job['name']]
            assert all(s['config'][key] == value for key, value in job['expected'].items()), job['name']
            assert account['runs'][job['name']]['status'] == 'COMPLETE'
            checks.append(job['name'])
    # The three modern controls share the exact selected full A training identity.
    main_a = summaries['qwen_s42_full_reference']
    for mode in ['current', 'mean', 'permuted']:
        control = summaries['qwen_s42_ablation_' + mode]
        assert control['config']['identity'] == main_a['config']['identity']
        for key in ['teacher_sha256', 'data_manifest_sha256', 'lam', 'temperature', 'source_sha256', 'core_sha256']:
            assert control['config'][key] == main_a['config'][key], (mode, key)
    rows = []
    groups = [('wt2', [42, 123, 456], ['ce', 'kd', 'wclip']),
              ('qwen', [42, 123, 456], ['ce', 'kd', 'reference', 'literature']),
              ('ts', [42], ['ce', 'kd', 'reference'])]
    for domain, seeds, methods in groups:
        for seed in seeds:
            ce = summaries[f'{domain}_s{seed}_full_ce']['selected_dev_nll']
            kd = summaries[f'{domain}_s{seed}_full_kd']['selected_dev_nll']
            for mode in methods:
                name = f'{domain}_s{seed}_full_{mode}'
                s = summaries[name]
                rows.append(dict(domain=domain, seed=seed, method=mode, run=name,
                    s0_dev_nll=s['s0_dev_nll'], selected_dev_nll=s['selected_dev_nll'], final_dev_nll=s['final_dev_nll'],
                    selected_step=s['selected_step'], gain_vs_CE=ce-s['selected_dev_nll'], gain_vs_KD=kd-s['selected_dev_nll'],
                    clip_fraction=s['clip_fraction'], nonfinite_fraction=s['nonfinite_fraction'],
                    warning=s.get('warning', ''), scope='development only; seed42 exploratory; paired initialization'))
    write_csv('results_multiseed_dev.csv', rows)
    aggregates = []
    for domain, seeds, methods in groups:
        for mode in methods:
            subset = [r for r in rows if r['domain'] == domain and r['method'] == mode]
            values = [r['selected_dev_nll'] for r in subset]
            gains = [r['gain_vs_CE'] for r in subset]
            aggregates.append(dict(domain=domain, method=mode, n_preparation_seeds=len(subset),
                mean_dev_nll=statistics.mean(values), sample_SD_dev_nll=statistics.stdev(values) if len(values)>1 else '',
                mean_gain_vs_CE=statistics.mean(gains), sample_SD_gain_vs_CE=statistics.stdev(gains) if len(gains)>1 else '',
                positive_gain_seeds=sum(g>0 for g in gains), negative_gain_seeds=sum(g<0 for g in gains),
                scope='development only; seed42 used for exploration; shared teacher within primary comparison'))
    write_csv('results_multiseed_dev_stats.csv', aggregates)
    controls = []
    for domain in ['wt2', 'qwen']:
        a = summaries[f'{domain}_s42_full_reference']['selected_dev_nll']
        ce = summaries[f'{domain}_s42_full_ce']['selected_dev_nll']
        names = [n for n in summaries if n.startswith(domain+'_s42_') and
                 any(part in n for part in ['_ablation_', '_fixed_effective_lambda', '_cost_control_'])]
        names += [f'{domain}_s42_full_{m}' for m in ['ce','kd','reference']]
        for name in sorted(names):
            s = summaries[name]
            controls.append(dict(domain=domain, seed=42, run=name, mode=s['config']['mode'],
                selected_dev_nll=s['selected_dev_nll'], final_dev_nll=s['final_dev_nll'], selected_step=s['selected_step'],
                gain_vs_CE=ce-s['selected_dev_nll'], A_advantage_over_control=s['selected_dev_nll']-a,
                clip_fraction=s['clip_fraction'], preclip_norm_mean=s['preclip_norm_mean'],
                update_norm_mean=s['update_norm_mean'], nonfinite_fraction=s['nonfinite_fraction'],
                allocation_gpu_hours=account['runs'][name]['gpu_hours'], scope='single-seed exploratory control'))
    write_csv('mechanism_controls_dev.csv', controls)
    teachers = []
    ce = summaries['qwen_s42_full_ce']['selected_dev_nll']
    for teacher_seed in [42, 123]:
        teacher = summaries[f'qwen_teacher_s{teacher_seed}']
        for mode in ['kd', 'reference']:
            name = f'qwen_s42_full_{mode}' if teacher_seed==42 else f'qwen_s42_teacher123_{mode}'
            s = summaries[name]
            teachers.append(dict(student_seed=42, teacher_adaptation_seed=teacher_seed, method=mode,
                teacher_dev_nll=teacher['selected_dev_nll'], student_s0_dev_nll=s['s0_dev_nll'],
                teacher_residual=s['s0_dev_nll']-teacher['selected_dev_nll'], selected_dev_nll=s['selected_dev_nll'],
                gain_vs_CE=ce-s['selected_dev_nll'], scope='shared base weights and same student; not independent student replications'))
    write_csv('teacher_repeat_dev.csv', teachers)
    fork_root = OUTPUT / 'analyses/wt2_s42_real_adamw_forks'
    forks = list(csv.DictReader((fork_root/'fork_results.csv').open()))
    horizons = []
    for h in [1,8,32,128]:
        for mode in ['kd','reference']:
            values = [float(r['A_H']) for r in forks if int(r['H'])==h and r['mode']==mode]
            assert len(values)==3
            horizons.append(dict(H=h, action=mode, mean_A_H_across_states=statistics.mean(values),
                positive_states=sum(v>0 for v in values), states=3, independent_training_seeds=1,
                scope='descriptive early/mid/late states of one A trajectory; not seed replication'))
    write_csv('fork_horizon_summary.csv', horizons)
    # Keep the compact raw mechanism measurements available to a browser reader.
    for name in ['fork_results.csv', 'local_diagnostics.csv', 'optimizer_diagnostics.csv']:
        (PHASE / ('wt2_' + name)).write_bytes((fork_root/name).read_bytes())
    online = read(OUTPUT/'analyses/wt2_s42_online_search_B/summary.json')
    decisions = read(OUTPUT/'analyses/wt2_s42_online_search_B/decisions.json')
    (PHASE/'online_search_B_summary.json').write_text(json.dumps(dict(**online,
        action_counts={str(k):v for k,v in Counter((r['mode'],r['lam']) for r in decisions).items()},
        discarded_updates=sum(r['discarded_updates'] for r in decisions),
        allocation_gpu_hours=account['runs']['wt2_s42_online_search_B']['gpu_hours']),indent=2)+'\n')
    charged = account['smoke_reserve_gpu_hours']+sum(r.get('gpu_hours',0) for r in account['runs'].values())
    last = max(r['finished_unix'] for r in account['runs'].values())
    audit = dict(snapshot=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        last_training_finished=datetime.fromtimestamp(last,ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
        allocation_status_counts=dict(Counter(r['status'] for r in account['runs'].values())),
        completed_training_summary_count=len(summaries), summaries_are_not_independent_confirmatory_experiments=True,
        parallel_manifest_jobs_verified=checks, modern_control_identity_match=True,
        selected_NLL_equals_recorded_validation_minimum=True,
        paired_S0_provenance_matches_within_seed=True,
        WT2_and_Qwen_each_have_three_distinct_prepared_S0_hashes=True,
        completed_summaries_nonfinite_fraction_zero=True, selected_checkpoint_presence_checked=True,
        checkpoint_contents_rehashed_in_this_audit=False,
        actual_gpu_hours=charged, ceiling_gpu_hours=account['ceiling'],
        failed_allocations={n:r for n,r in account['runs'].items() if r['status']=='FAILED'},
        failed_fork_isolated_retry_complete=read(OUTPUT/'analyses/wt2_state_replay_smoke_idle_retry/summary.json')['rows']==6,
        modern_test_lock_exists=(PHASE/'modern_test_lock.json').exists(),
        modern_evaluation_summary_count=len(list((OUTPUT/'modern_evaluation').glob('*/summary.json'))),
        training_complete=True, final_test_evaluation_complete=False, manuscript_reconstruction_complete=False)
    assert not audit['modern_test_lock_exists'] and audit['modern_evaluation_summary_count']==0
    (PHASE/'TRAINING_COMPLETION_AUDIT.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps({k:v for k,v in audit.items() if k not in ['failed_allocations','parallel_manifest_jobs_verified']},indent=2))


if __name__ == '__main__':
    main()
