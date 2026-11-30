"""Read-only endpoint analysis and compact exports; no model/data selection."""
import csv,json,math,statistics
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[4];PHASE=Path(__file__).resolve().parent.parent
OUT=ROOT/'outputs/phase5b';RUNS=OUT/'modern_runs';OLD=ROOT/'outputs/phase5/modern_runs'
def read(p):return json.loads(p.read_text())
def csvwrite(name,rows):
    if not rows:return
    with (PHASE/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def mean(x):return statistics.mean(x)
def sd(x):return statistics.stdev(x) if len(x)>1 else None
def main():
    lock=read(PHASE/'modern_test_lock.json');ledger=read(OUT/'accounting.json');rows=[];evals={};summaries={}
    for e in lock['endpoints']:
        name=e['name'];r=RUNS/name if (RUNS/name).exists() else OLD/name;s=read(r/'summary.json');ev=read(OUT/'modern_evaluation'/(name+'_best')/'summary.json')
        assert ev['checkpoint_sha256']==lock['checkpoints'][name+'/best.pt']
        key=(e['method'],e['seed']);evals[key]=ev;summaries[key]=s
        rows.append(dict(method=e['method'],seed=e['seed'],run=name,source='new Phase5B' if r.parent==RUNS else 'reused Phase5',dev_nll=s['selected_dev_nll'],test_nll=ev['test_nll'],rougeL=ev['rougeL'],selected_step=s['selected_step'],s0_dev_nll=s['s0_dev_nll'],teacher_dev_nll=s['teacher_dev_nll'],clip_fraction=s['clip_fraction'],preclip_norm_mean=s['preclip_norm_mean'],update_norm_mean=s['update_norm_mean'],nonfinite_fraction=s['nonfinite_fraction'],warning=s['warning'],original_training_gpu_hours=s['gpu_hours']))
    for r in rows:
        ce=evals[('ce',r['seed'])];ce_s=summaries[('ce',r['seed'])]
        r['teacher_residual_advantage_over_S0']=r['s0_dev_nll']-r['teacher_dev_nll'] if r['teacher_dev_nll'] is not None else None
        r.update(dev_gain_vs_ce=ce_s['selected_dev_nll']-r['dev_nll'],test_gain_vs_ce=ce['test_nll']-r['test_nll'],rougeL_gain_vs_ce=r['rougeL']-ce['rougeL'])
    for r in rows:
        r['one_use_training_gpu_hours_including_reference']=r['original_training_gpu_hours']+(summaries[('ce',r['seed'])]['gpu_hours'] if r['method']=='A' else 0.)
    csvwrite('results_multiseed.csv',rows)
    optkeys=['method','seed','run','selected_step','clip_fraction','preclip_norm_mean','update_norm_mean','nonfinite_fraction','warning']
    csvwrite('optimization_audit.csv',[{k:r[k] for k in optkeys} for r in rows])
    stats=[]
    for method in ['kd','A','current','literature','weighted_ce']:
        rr=[r for r in rows if r['method']==method]
        for metric in ['dev_gain_vs_ce','test_gain_vs_ce','rougeL_gain_vs_ce']:
            x=[r[metric] for r in rr];stats.append(dict(method=method,metric=metric,n_seeds=len(x),mean=mean(x),sample_sd=sd(x),positive=sum(v>0 for v in x),negative=sum(v<0 for v in x),zero=sum(v==0 for v in x)))
    csvwrite('results_stats.csv',stats)
    pair=[];boots=[]
    for other in ['ce','kd','A','literature','weighted_ce']:
        for seed in [42,123,456]:
            if (other,seed) not in evals:continue
            cur=evals[('current',seed)];base=evals[(other,seed)];cu=summaries[('current',seed)];bs=summaries[(other,seed)]
            pair.append(dict(seed=seed,current_run=cur['run'],comparator=other,comparator_run=base['run'],dev_nll_gain=bs['selected_dev_nll']-cu['selected_dev_nll'],test_nll_gain=base['test_nll']-cur['test_nll'],rougeL_gain=cur['rougeL']-base['rougeL']))
            def docs(ev,kind):
                p=OUT/'modern_evaluation'/(ev['run']+'_best')/kind
                return [json.loads(l) for l in p.read_text().splitlines()] if kind.endswith('jsonl') else read(p)
            a,b=docs(cur,'generations.jsonl'),docs(base,'generations.jsonl')
            assert [d['document_hash'] for d in a]==[d['document_hash'] for d in b]
            delta=np.array([x['rougeL']-y['rougeL'] for x,y in zip(a,b)]);rng=np.random.default_rng(20261125)
            boot=[float(delta[rng.integers(0,len(delta),len(delta))].mean()) for _ in range(2000)]
            lo,hi=np.quantile(boot,[.025,.975]);boots.append(dict(seed=seed,comparator=other,metric='rougeL_current_minus_comparator',documents=len(delta),effect=float(delta.mean()),low=float(lo),high=float(hi),uncertainty='paired documents conditional on fixed trained checkpoints; not training-seed uncertainty'))
    for r in pair:r['dev_test_nll_direction_agreement']=(r['dev_nll_gain']>0)==(r['test_nll_gain']>0) if r['dev_nll_gain']!=0 and r['test_nll_gain']!=0 else 'zero_effect'
    csvwrite('paired_current_comparisons.csv',pair);csvwrite('paired_document_bootstrap.csv',boots)
    resource=read(PHASE/'resource_gate.json');costs=resource['costs'];csvwrite('cost_same_gpu.csv',costs)
    costmap={r['name']:r for r in costs};paired_cost=costmap['cost_gpu_ce16']['step_seconds']+costmap['cost_gpu_A16']['step_seconds'];current_cost=costmap['cost_gpu_current16']['step_seconds']
    logging_rows=[]
    for method,oldname,newname in [('ce','cost_ce16','cost_gpu_ce16'),('A','cost_A16','cost_gpu_A16'),('current','cost_current16','cost_gpu_current16'),('old_current','cost_old_current16','cost_gpu_old_current16')]:
        for device,name in [('cpu',oldname),('cuda',newname)]:
            path=RUNS/name/'summary.json'
            if not path.exists():continue
            ss=read(path);mm=[json.loads(l) for l in (RUNS/name/'metrics.jsonl').read_text().splitlines()][8:]
            logging_rows.append(dict(method=method,snapshot_device=device,gpu=0,steps=len(mm),steady_seconds_per_update=mean([r['update_seconds'] for r in mm]),snapshot_seconds=mean([r.get('parameter_snapshot_seconds',r.get('cpu_snapshot_seconds')) for r in mm]),update_norm_seconds=mean([r['update_norm_seconds'] for r in mm]),peak_memory_GiB=ss['peak_memory_GiB'],training_rng_changed=False))
    csvwrite('cost_logging_comparison.csv',logging_rows)
    allocation=[dict(name=k,status=v['status'],gpu=v['gpu'],gpu_hours=v.get('gpu_hours'),reserved_gpu_hours=v['reservation']) for k,v in ledger['runs'].items()];csvwrite('budget_accounting.csv',allocation)
    spent=sum(r['gpu_hours'] for r in allocation if r['gpu_hours'] is not None)
    assert all(r['status']=='COMPLETE' for r in allocation), 'Failed/live allocation must be audited before final claims'
    assert spent<=40
    extension=read(PHASE/'teacher_extension.json')
    win=read(PHASE/'literature_selection.json');eq=read(PHASE/'equivalence_audit.json')
    def stat(m,metric):return next(r for r in stats if r['method']==m and r['metric']==metric)
    def fmt(r):return f"{r['mean']:+.6f}"+(f" ± {r['sample_sd']:.6f}" if r['sample_sd'] is not None else ' (single seed)')+f"; positive {r['positive']}/{r['n_seeds']}"
    ap=[r['test_nll_gain'] for r in pair if r['comparator']=='A']
    curr=stat('current','test_gain_vs_ce');litp=[r['test_nll_gain'] for r in pair if r['comparator']=='literature'];wce=next(r for r in pair if r['comparator']=='weighted_ce')
    table='| Method | Dev gain vs CE | Test gain vs CE | ROUGE-L gain vs CE |\n|---|---|---|---|\n'+'\n'.join(f"| {m} | {fmt(stat(m,'dev_gain_vs_ce'))} | {fmt(stat(m,'test_gain_vs_ce'))} | {fmt(stat(m,'rougeL_gain_vs_ce'))} |" for m in ['kd','A','current','literature','weighted_ce'])
    report=f'''# Phase 5B final report

Status: COMPLETE. Core training and locked final evaluation completed. Total new allocation cost {spent:.6f} GPUh / 40. Teacher extension status: {extension['status']}. No Phase 6, manuscript edits, or submission. Historical Phase 5 costs are disclosed separately, not charged twice.

## Protocol and selection

Baseline cdb90fbf266af296e505b3d1ec47f625f5d79f9b. PROTOCOL.json was frozen before new training. Same S0, split hashes, per-seed order, 1M response targets, lr=5e-6, T=1, AdamW, clip=1, and S0-inclusive dev checkpoint selection. Four directly-on-Qwen 250k-target screens selected {win['method']} lambda={win['lam']} by final dev NLL. This finite baseline grid is not exhaustive tuning. Current and weighted CE use lambda=1. Tuned ordinary KD remains the Phase 5 lambda=0.25 baseline. Final test did not select any configuration/checkpoint.

Seed-42 old-current reuse permitted: {eq['seed42_reuse_allowed']}. See equivalence_audit.json for exact multi-step checks; no inference from zero dropout alone. New-seed replication retains independent student S0 preparation but shares pretrained base, data and teacher, so it does not measure independent teacher uncertainty.

## Results

Positive NLL gain means lower NLL than matched CE. ± denotes sample SD across three student seeds. ROUGE-L is F1 on [0,1]. Seed 42 participates in development selection; three-seed estimates include that exploratory seed. Weighted CE has one seed only.

{table}

Current minus independent-reference A test-NLL benefit (NLL_A−NLL_current): {mean(ap):+.6f} ± {sd(ap):.6f}, positive {sum(x>0 for x in ap)}/3. This is not a formal equivalence test.

Current minus selected literature test-NLL benefit (NLL_literature−NLL_current): {mean(litp):+.6f} ± {sd(litp):.6f}, positive {sum(x>0 for x in litp)}/3. Current minus weighted-CE benefit: {wce['test_nll_gain']:+.6f}, seed 42 only. These are observed comparisons, not an equivalence margin or proof of a general mechanism. Inspect results_multiseed.csv and paired_current_comparisons.csv for individual values. Generation bootstrap intervals resample the same 512 documents within each seed and are distinct from variation across training seeds.

## Costs and optimization

The same-GPU 16-update benchmark, identical every-step logging, measures steady current {current_cost:.4f} s/update versus A+independent CE {paired_cost:.4f} s/update (current ratio {current_cost/paired_cost:.4f}). This is a short steady-state microbenchmark, not a matched full-run wall-time claim. Both A stages are charged once; amortized reference reuse is a different costing scenario. Parameter snapshot and update-norm seconds are explicitly exported. All new formal runs use CUDA snapshots after exact deterministic logging-equivalence validation; every-step frequency is unchanged. Historical baselines used CPU snapshots. New run wall-time includes loading, validation and checkpoints. There is no extra current reference forward.

CLIP_SATURATION_WARNING remains attached to saturated arms. Finite gradients do not eliminate optimization confounding. Parameter gradient norms and actual AdamW update norms are recorded. Weighted CE still requires teacher inference. The adapted teacher has worse dev likelihood than the student; size, adaptation history and quality are not causally isolated. Optional teacher status: {extension['status']}; exact budget gate and development result are in teacher_extension.json. Any adapted-teacher pair is seed42 only and changes training history/data exposure as well as likelihood; it is not a pure NLL intervention. Additional endpoints, if any, appear separately in results_multiseed.csv.

## Scientific interpretation boundaries

The target constraint is a forward KL(q||t) projection and is gradient-equivalent to adaptive CE/KD weighting at T=1. Its gold-logit derivative does not oppose CE at fixed logits, but that is not a no-degradation theorem for parameters, AdamW or test performance. The current-versus-A comparison does not establish independent-reference necessity. Current versus weighted CE is a one-seed check of retaining teacher non-target structure, not proof of a universal dark-knowledge mechanism. ATKD, AEKT, NKD and ToDi already cover related adaptive/target/non-target ideas; no first-of-kind claim is made.

Preserved Phase 5 boundaries: WT2 A failed to beat tuned KD; TinyStories A failed in its seed-42 pilot; B was a finite online-search control, not a successful new controller. Protocols are not pooled. ROUGE-L measures overlap with synthetic summaries, not factual reliability or broad instruction ability. A short screening endpoint is never substituted for the full CE comparator.
'''
    (PHASE/'REPORT.md').write_text(report)
    zh=f'''# Phase 5B 中文总结

核心实验与最终评估已完成，新增计费 {spent:.4f}/40 GPU 小时。未启动 Phase 6 或改写旧稿。可选教师扩展状态：{extension['status']}，详情见 teacher_extension.json；不得解释为只改变教师 NLL 的纯因果实验。当前学生目标修正的公式与自适应 CE/KD 加权等价，独立 CE 参考不再作为不可替代性主张。

current 对 CE 的 test NLL 配对收益：{fmt(curr)}。直接在 Qwen 上筛选出的现代基线为 {win['method']}、λ={win['lam']}；current 对它的 test NLL 收益均值 {mean(litp):+.6f}，sample SD {sd(litp):.6f}，正向 {sum(x>0 for x in litp)}/3。对 matched weighted-CE 的 seed42 收益 {wce['test_nll_gain']:+.6f}。负值必须解释为 current 更差，不能淡化成成功。

{table}

同卡同日志的短程成本为 current {current_cost:.4f} 秒/步，A 加独立 CE 参考 {paired_cost:.4f} 秒/步。该比值属于稳态短测，不能冒充同卡完整训练总时间。保留 CLIP_SATURATION_WARNING；逐方法梯度、实际更新和 clipping 见 optimization_audit.csv。旧 current seed42 是否复用：{eq['seed42_reuse_allowed']}。

生成指标采用冻结的 512 篇相同测试文档和 greedy128 协议；文档 bootstrap 不等于训练种子不确定性。教师 dev NLL 较弱、有限调参网格、seed42 参与开发选择、weighted-CE 只有一个种子，均是结论边界。WT2 不胜调优 KD 与 TinyStories A 失败保持不变。完整逐 seed 数值、成本和溯源见本目录 CSV 与 REPORT.md。
'''
    (PHASE/'SUMMARY_ZH.md').write_text(zh)
    story=f'''# One-page conference storyline (evidence-bounded, not manuscript text)

Question: Can a current-student one-sided correction retain useful supervised distillation signals without the cost of an independent CE reference?

Construction: Clamp teacher gold mass below by detached current-student gold mass; preserve conditional non-target teacher probabilities. Use the same training forward. Explicitly disclose equivalence to adaptive CE/KD weighting and prior adaptive target/non-target work. The gold-logit property is local, not a generalization guarantee.

Experimental backbone: Frozen Qwen3-1.7B to 0.6B supervised summary adaptation; paired S0 for three student seeds; reuse tuned CE/KD/A; directly screen ATKD/ToDi on the actual task; compare matched teacher-dependent weighted CE at seed42. Lock dev-selected checkpoints before all test NLL and fixed ROUGE-L evaluations.

Observed result: current test gain vs CE {fmt(curr)}; gain vs selected literature {mean(litp):+.6f} ± {sd(litp):.6f}; gain vs weighted CE {wce['test_nll_gain']:+.6f} (one seed). Preserve negative or mixed signs. Do not promote a method-success narrative if the controlled comparison fails. Tables: results_multiseed/results_stats; paired_current_comparisons; cost_same_gpu/optimization_audit; paired_document_bootstrap.

Cost: same-GPU steady update ratio current/(A+reference) {current_cost/paired_cost:.4f}; report full-run allocated costs separately. References are not free, and weighted CE still calls the teacher.

Boundaries: teacher weaker in dev NLL; shared teacher and pretrained student; saturated clipping; finite baseline grid; synthetic-reference ROUGE; seed42 development exposure; one-seed weighted-CE mechanism check. WT2 and TinyStories failures delimit scope. No Grassmann-specific or universal KD claim, no independent-reference indispensability, no novelty by exclusion, and no short-horizon-to-final-performance inference.
'''
    (PHASE/'CONFERENCE_STORYLINE.md').write_text(story)
    provenance=dict(baseline_commit='cdb90fbf266af296e505b3d1ec47f625f5d79f9b',lock=lock,ledger=ledger,old_evidence_modified=False,source_configurations=[dict(run=r['run'],source_sha256=summaries[(r['method'],r['seed'])]['config']['source_sha256'],core_sha256=summaries[(r['method'],r['seed'])]['config']['core_sha256'],S0_sha256=summaries[(r['method'],r['seed'])]['config']['identity']['S0_sha256']) for r in rows])
    (PHASE/'provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    (PHASE/'provenance.md').write_text('# Phase 5B provenance\n\nSee provenance.json for endpoint/checkpoint/source/S0 hashes and the complete compact allocation ledger. PROTOCOL.json preceded all new training. Test-lock checksums were written only after development selections were complete. Raw logs, checkpoints, per-document predictions and datasets remain under ignored outputs and are not uploaded. No old submission or frozen evidence was edited.\n')
    (PHASE/'GPT_HANDOFF.md').write_text('# Phase 5B handoff\n\nStatus COMPLETE, STOP. Read REPORT.md, SUMMARY_ZH.md and METHOD_AND_PRIOR_ART.md. Exact endpoints are in results_multiseed.csv; mean/sample SD in results_stats.csv; paired comparisons and document bootstrap are separate. Do not treat dev as test, one-seed weighted CE as a replication, or microbenchmark cost as full-run throughput. No new training, Phase 6 or submission is authorized by this handoff. Local completion watcher handles compact Git publication.\n')
if __name__=='__main__':main()
