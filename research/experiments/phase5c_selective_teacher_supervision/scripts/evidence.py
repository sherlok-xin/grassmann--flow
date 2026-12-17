"""Local CPU reporting. Never load an unlocked new test file or change selection."""
import argparse, csv, hashlib, json, math, statistics as st
from pathlib import Path
import numpy as np
from budget import HERE, OUT, read
from jobs import load, summary, RUNS, SEEDS, SAM_TEACHER, screens, endpoints

EXP=HERE.parent
ROOT=HERE.parents[3]
B=EXP.parent/'phase5b_lightweight_target_correction'
A=EXP.parent/'phase5_ce_reference_distillation'
PAPER=ROOT/'论文投稿/conference_phase5c'
TABLES=PAPER/'tables'
MEAN=st.mean
SD=st.stdev
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def csvrows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def lines(p):return list(map(json.loads,p.read_text().splitlines()))
def writecsv(p,rows):
    assert rows
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        w.writeheader();w.writerows(rows)
def verify(x,y):
    if not math.isclose(float(x),float(y),rel_tol=1e-11,abs_tol=1e-11):raise ValueError((x,y))

class Evidence:
    def __init__(self):
        self.rows={};self.docs={};self.paired=[];self.ids={};self.sources=[];self.cases=[]
        self.doc_loss={};self.breadth={}
    def ingest(self,task,method,seed,name,ck,legacy=None):
        base=OUT.parent/'phase5b' if legacy else OUT
        recovery='_resume' if name==SAM_TEACHER else ''
        ev=base/'modern_evaluation'/(name+'_'+ck[:-3]+recovery);s=load(ev/'summary.json')
        lock=(B if legacy else EXP)/('teacher123_test_lock.json' if name.startswith('teacher123_') else 'modern_test_lock.json')
        assert s['test_lock_sha256']==sha(lock)
        if not legacy:
            assert s['checkpoint_sha256']==load(lock)['checkpoints'][name+'/'+ck]
            assert read()['eval_'+name+recovery]['status']=='done'
            assert read()[name]['status']=='done' and summary(name)['status']=='COMPLETE'
            if recovery:
                original=ev.with_name(name+'_best')
                assert read()['eval_'+name]['status']=='failed' and s['resumed_prefix']==376
                assert sha(original/'generations.jsonl')==s['prefix_sha256']
                assert load(original/'test_nll_documents.json')==load(ev/'test_nll_documents.json')
                assert lines(original/'generations.jsonl')==lines(ev/'generations.jsonl')[:376]
        nll=load(ev/'test_nll_documents.json');gen=lines(ev/'generations.jsonl')
        ids=[r['document_hash'] for r in nll];keys=[r['document_hash'] for r in gen]
        assert ids==sorted(set(ids)) and ids[:len(keys)]==keys
        assert (len(ids),len(keys))==((3322,512) if task=='smol' else (801,801))
        counts=[r['targets'] for r in nll];total=sum(counts)
        assert total==s['response_targets']==(143395 if task=='smol' else 20696)
        assert self.ids.setdefault(task,(ids,counts))==(ids,counts)
        value=sum(r['nll_sum'] for r in nll)/total
        rouge=np.array([r['rougeL'] for r in gen]);verify(value,s['test_nll']);verify(rouge.mean(),s['rougeL'])
        key=(task,method,seed);assert key not in self.rows
        self.docs[key]=rouge
        self.doc_loss[key]=np.array([r['nll_sum'] for r in nll],dtype=np.float64)
        for item in gen[:3]:self.cases.append(dict(task=task,method=method,seed=seed,**item))
        self.sources.append(dict(run=name,evaluation=str(ev.relative_to(ROOT)),checkpoint_sha256=s['checkpoint_sha256'],
            lock_sha256=sha(lock),generation_sha256=sha(ev/'generations.jsonl'),nll_sha256=sha(ev/'test_nll_documents.json')))
        row=dict(task=task,method=method,seed=seed,run=name,origin='5B' if legacy else '5C',
                 test_nll=value,rougeL=float(rouge.mean()),targets=total,docs=len(ids),gen_docs=len(keys),
                 length=s.get('mean_length',''),empty=MEAN(int(not r['prediction'].strip()) for r in gen),
                 truncated=s.get('truncated_rate',''))
        if legacy:
            for k in ['test_nll','rougeL']:verify(legacy[k],row[k])
            for k in ['dev_nll','s0_dev_nll','teacher_dev_nll','selected_step','clip_fraction',
                      'preclip_norm_mean','update_norm_mean','nonfinite_fraction','warning']:
                row[k]=legacy[k]
            row['training_h']=float(legacy['one_use_training_gpu_hours_including_reference'])
            row['cost_basis']='legacy wall; CE cache included; A both stages'
        else:
            q=summary(name);f=load(lock)['selection'][name]
            row.update(dev_nll=f['dev_nll'],selected_step=f['step'],training_h=read()[name]['charge']/3600,
                       cost_basis='child elapsed + 1s',mode=f['mode'],lam=f['lam'])
            for k in ['s0_dev_nll','teacher_dev_nll','clip_fraction','preclip_norm_mean','update_norm_mean',
                      'nonfinite_fraction','warning']:row[k]=q[k]
            verify(row['empty'],s['empty_rate']);verify(row['length'],MEAN(r['length'] for r in gen))
            verify(row['truncated'],MEAN(r['truncated'] for r in gen))
        self.rows[key]=row

    def legacy(self):
        for r in csvrows(B/'results_multiseed.csv'):
            m=r['method'];self.ingest('smol','atkd' if m=='literature' else m,int(r['seed']),r['run'],'best.pt',r)
        assert len(self.rows)==18

    def teacher_nll(self):
        """Use all 801 validated teacher-forced rows; do not report a partial ROUGE."""
        from evaluate_modern import RECOVERED_NLL
        from followup import ORIGINAL_LOCK
        path=OUT/'modern_evaluation'/f'{SAM_TEACHER}_best'/'test_nll_documents.json'
        lock=EXP/'modern_test_lock.json'
        assert sha(path)==RECOVERED_NLL and sha(lock)==ORIGINAL_LOCK
        assert read()['eval_'+SAM_TEACHER]['status']=='failed'
        h=load(lock)['checkpoints'][SAM_TEACHER+'/best.pt'];q=summary(SAM_TEACHER)
        assert h==q['selected_sha256'] and read()[SAM_TEACHER]['status']=='done'
        rows=load(path);n=sum(r['targets'] for r in rows)
        assert n==20696 and len(rows)==801
        assert self.ids['samsum']==([r['document_hash'] for r in rows],[r['targets'] for r in rows])
        self.rows['samsum','teacher',42]=dict(task='samsum',method='teacher',seed=42,run=SAM_TEACHER,
            origin='5C; NLL only',dev_nll=q['selected_dev_nll'],selected_step=q['selected_step'],
            test_nll=sum(r['nll_sum'] for r in rows)/n,targets=n,docs=len(rows))
        self.sources.append(dict(run=SAM_TEACHER,evaluation=str(path.parent.relative_to(ROOT)),checkpoint_sha256=h,
            lock_sha256=sha(lock),nll_sha256=RECOVERED_NLL))

    def fresh(self,primary_only=False):
        selected=load(EXP/'modern_test_lock.json');assert not selected['test_used_for_selection']
        needed=endpoints(load(EXP/'promotion.json')['promote'])
        assert set(selected['selection'])==set(needed)
        for rec in selected['checkpoints']:
            name,ck=rec.split('/');s=selected['selection'][name];m=s['mode']
            if name==SAM_TEACHER and primary_only:continue
            train=summary(name)
            assert not (train['nonfinite_fraction'] or train['test_evaluated'] or train['smoke'])
            if ck=='best.pt':
                assert train['selected_sha256']==selected['checkpoints'][rec]
                pick=min(load(RUNS/name/'selection.json'),key=lambda v:v['dev_nll'])
                assert (s['step'],s['dev_nll'])==(pick['step'],pick['dev_nll'])
            if name==SAM_TEACHER:m='teacher'
            elif name.startswith('sam_s0_'):m='start'
            self.ingest(s['task'],m,s['seed'],name,ck)
        if primary_only:self.teacher_nll()

    def array(self,task,m,k):return np.array([float(self.rows[task,m,s][k]) for s in SEEDS])
    def methods(self,t):
        return [m for m in ('ce','kd','A','atkd','dkd','aekt','gate','current','keep_mass') if all((t,m,s) in self.rows for s in SEEDS)]
    def compare(self):
        self.paired=[]
        for t in self.ids:
            n=len(self.docs[t,'ce',42]);draws=np.random.default_rng(20261215).integers(n,size=(2000,n))
            lengths=np.array(self.ids[t][1]);assert np.all(lengths>0)
            shots=np.random.default_rng(20261215).integers(len(lengths),size=(2000,len(lengths)))
            denominator=lengths[shots].sum(axis=1)
            names=self.methods(t)
            for m in names:
                for ref in dict.fromkeys(['ce']+(names if m in ('current','keep_mass') else (['dkd','kd'] if m=='gate' else []))):
                    if m==ref:continue
                    delta=self.array(t,ref,'test_nll')-self.array(t,m,'test_nll')
                    rd=self.array(t,m,'rougeL')-self.array(t,ref,'rougeL')
                    doc=np.stack([self.docs[t,m,i]-self.docs[t,ref,i] for i in SEEDS])
                    assert np.allclose(rd,doc.mean(axis=1),atol=1e-12,rtol=0)
                    sums=np.stack([self.doc_loss[t,ref,i]-self.doc_loss[t,m,i] for i in SEEDS])
                    assert np.allclose(sums.sum(1)/lengths.sum(),delta,atol=1e-11,rtol=0)
                    lower,upper=np.quantile(sums.mean(0)[shots].sum(1)/denominator,[.025,.975])
                    dev=self.array(t,ref,'dev_nll')-self.array(t,m,'dev_nll')
                    if m=='current':
                        self.breadth[t,ref]=document_crosswalk(t,ref,lengths,sums.mean(0),doc.mean(0))
                    for j,seed in enumerate([*SEEDS,'mean']):
                        avg=seed=='mean';v=doc.mean(axis=0) if avg else doc[j]
                        lo,hi=np.quantile(v[draws].mean(axis=1),[.025,.975])
                        self.paired.append(dict(task=t,method=m,reference=ref,seed=seed,
                            nll_gain=delta.mean() if avg else delta[j],sample_sd=delta.std(ddof=1) if avg else '',
                            better_nll=int((delta>0).sum()) if avg else '',delta_rouge=rd.mean() if avg else rd[j],
                            rouge_sd=rd.std(ddof=1) if avg else '',better_rouge=int((rd>0).sum()) if avg else '',
                            lower_doc_ci=lo,upper_doc_ci=hi,gen_docs=n,dev_gain=dev.mean() if avg else dev[j],
                            nll_docs=len(lengths),nll_doc_lo=lower if avg else '',nll_doc_hi=upper if avg else '',
                            relative_ppl_pct=100*math.expm1(-(delta.mean() if avg else delta[j]))))
    def pair(self,t,m,ref):
        return [r for r in self.paired if (r['task'],r['method'],r['reference'])==(t,m,ref)]

    def publish(self,folder):
        folder.mkdir(parents=True,exist_ok=True)
        writecsv(folder/'results_multiseed.csv',list(self.rows.values()))
        writecsv(folder/'paired_effects.csv',self.paired)
        writecsv(folder/'evidence_index.csv',self.sources)
        writecsv(folder/'document_crosswalk.csv',list(self.breadth.values()))
        # Text and token IDs remain under ignored outputs, never in compact tables.
        (OUT/('cases_'+folder.name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in self.cases))

def document_crosswalk(task,ref,lengths,sums,rouge):
    """Fixed-checkpoint descriptive counts; never treat seed-document pairs as IID."""
    n=len(rouge);per_doc=sums/lengths;eps=1e-12
    assert 0<n<=len(lengths) and np.isfinite(per_doc).all() and np.isfinite(rouge).all()
    def groups(x):return {'win':x>eps,'tie':np.abs(x)<=eps,'loss':x< -eps}
    out=dict(task=task,reference=ref,method='current',seeds=len(SEEDS),tie_tolerance=eps,
             nll_docs=len(lengths),gen_docs=n,median_doc_gain=float(np.median(per_doc)),
             common_token_gain=float(sums[:n].sum()/lengths[:n].sum()))
    mask=groups(per_doc);rg=groups(rouge)
    for k,v in mask.items():
        out['all_nll_'+k]=int(v.sum());out['common_nll_'+k]=int(v[:n].sum())
        out['common_rouge_'+k]=int(rg[k].sum())
        for q,r in rg.items():out['nll_'+k+'_rouge_'+q]=int(np.count_nonzero(v[:n]&r))
        assert sum(out['nll_'+k+'_rouge_'+q] for q in rg)==out['common_nll_'+k]
    assert sum(out['common_nll_'+k] for k in mask)==n
    assert sum(out['all_nll_'+k] for k in mask)==len(lengths)
    return out

def trajectory(e,folder):
    """Pre-existing dev snapshots, not a new checkpoint selection rule."""
    rows=[]
    for task in ('smol','samsum'):
        for seed in SEEDS:
            current=(OUT.parent/f'phase5b/modern_runs/current_s{seed}' if task=='smol'
                     else RUNS/f'samsum_current_{seed}')
            gate=RUNS/f'{task}_gate_{seed}'
            x,y=[load(d/'config.json') for d in (current,gate)]
            assert x['mode']=='current' and y['mode']=='gate'
            assert all(x[k]==y[k] for k in ('identity','teacher_sha256','core_sha256','snapshot_device',
                                              'temperature','lam','eval_targets','data_manifest_sha256'))
            assert x['lam']==x['temperature']==1 and not x['legacy_current']
            left,right=[load(d/'selection.json') for d in (current,gate)]
            assert len(left)==len(right)==3
            for m,path,snap in [('current',current,left),('gate',gate,right)]:
                best=min(snap,key=lambda a:a['dev_nll'])
                assert best==snap[-1] and int(e.rows[task,m,seed]['selected_step'])==best['step']
                verify(e.rows[task,m,seed]['dev_nll'],best['dev_nll'])
            for stage,a,b in zip(('start','half','last'),left,right):
                assert (a['targets'],a['step'])==(b['targets'],b['step'])
                if stage=='start':verify(a['dev_nll'],b['dev_nll'])
                rows.append(dict(task=task,seed=seed,stage=stage,targets=a['targets'],step=a['step'],
                    current=a['dev_nll'],gate=b['dev_nll'],dev_gain=b['dev_nll']-a['dev_nll'],
                    teacher=x['teacher_sha256'],start=x['identity']['S0_sha256'],plan=x['identity']['plan_sha256'],
                    current_trace=sha(current/'selection.json'),gate_trace=sha(gate/'selection.json')))
    writecsv(folder/'matched_dev.csv',rows)
    return rows

def primary_job(n):
    return not (n.startswith(('teacher123_','probe123_','eval_teacher123_')) or
                n in ('teacher_stop_probe','eval_sam_teacher_r1_resume','diagnostics'))

def teacher_pair(e,folder):
    """The second teacher changes the independent variable, not the seed count."""
    from followup import PAIR, TEACHER, ORIGINAL_LOCK
    lock=load(EXP/'teacher123_test_lock.json')
    assert lock['parent_sha256']==sha(EXP/'modern_test_lock.json')==ORIGINAL_LOCK
    assert lock['teacher_sha256']==TEACHER and not lock['test_used_for_selection']
    assert set(lock['selection'])==set(PAIR)
    other=Evidence();other.ids['smol']=e.ids['smol'];rows=[]
    for n in PAIR:
        m=n.split('_')[1]
        cfg=summary(n)['config'];assert cfg['teacher_sha256']==TEACHER and cfg['seed']==42
        assert cfg['identity']==summary('smol_gate_42')['config']['identity']
        other.ingest('smol',m,42,n,'best.pt')
    for seed,data in [(42,e),(123,other)]:
        x,y=(data.rows['smol',m,42] for m in ['current','gate'])
        verify(x['teacher_dev_nll'],y['teacher_dev_nll'])
        for r in [x,y]:
            idx=next(s for s in data.sources if s['run']==r['run'])
            rows.append(dict(teacher_seed=seed,student_seed=42,method=r['method'],
                teacher_dev_nll=x['teacher_dev_nll'],dev_nll=r['dev_nll'],step=r['selected_step'],
                test_nll=r['test_nll'],rougeL=r['rougeL'],gate_minus_current_nll=y['test_nll']-x['test_nll'],
                current_minus_gate_rouge=x['rougeL']-y['rougeL'],**idx))
    writecsv(folder/'teacher_pair.csv',rows)
    return rows

def ledger(folder,primary_only=False):
    jobs=read();rows=[]
    if primary_only:
        jobs={n:j for n,j in jobs.items() if primary_job(n)}
        assert len(jobs)==66 and all(j['status']!='running' for j in jobs.values())
    for j,r in jobs.items():
        row=dict(job=j,stage=r['category'],gpu=r['gpu'],status=r['status'],start_epoch=r['start'],
                 elapsed_h=(r['end']-r['start'])/3600 if 'end' in r else '',
                 charged_h=r['charge']/3600 if 'end' in r else '',reservation_h=r['charge']/3600 if 'end' not in r else '',
                 returncode=r.get('returncode',''))
        rows.append(row)
    writecsv(folder/'budget.csv',rows)
    total=sum(r['charge'] for r in jobs.values())/3600
    train=sum(r['charge'] for r in jobs.values() if r['category']=='train')/3600
    assert total<=41.92 and train<=51.95
    return train,total

def optimization(folder,primary_only=False):
    data=[]
    for d in sorted(RUNS.iterdir()):
        if primary_only and not primary_job(d.name):continue
        if not (d/'summary.json').is_file():continue
        s=summary(d.name);c=s['config'];steps=lines(d/'metrics.jsonl')
        assert len(steps)==s['steps'] and steps[-1]['targets']==s['targets'] and all(r['nonfinite']==0 for r in steps)
        for k,v in [('clipped','clip_fraction'),('preclip_norm','preclip_norm_mean'),('update_norm','update_norm_mean')]:
            verify(MEAN(float(r[k]) for r in steps),s[v])
        data.append(dict(name=d.name,task=c['task'],role=c['role'],mode=c['mode'],lam=c['lam'],seed=c['seed'],
            smoke=s['smoke'],steps=s['steps'],targets=s['targets'],selected_step=s['selected_step'],
            initial=s['s0_dev_nll'],selected=s['selected_dev_nll'],terminal=s['final_dev_nll'],
            clip=s['clip_fraction'],norm=s['preclip_norm_mean'],update=s['update_norm_mean'],
            nonfinite=s['nonfinite_fraction'],warning=s['warning'],rate=s['steady_response_targets_per_second'],
            wall_h=s['gpu_hours'],peak_GiB=s['peak_memory_GiB'],gpu=c['gpu'],
            plan=c['identity']['plan_sha256'],s0=c['identity']['S0_sha256'],teacher=c['teacher_sha256'],
            sha256=sha(d/'summary.json'),source=c['source_sha256'],loss=c['selective_sha256']))
    writecsv(folder/'optimization.csv',data)

def times(folder):
    from jobs import timing
    stage=lines(OUT/'timing_windows.jsonl')
    assert [r['job'] for r in stage]==[v[0] for v in timing(load(EXP/'promotion.json')['promote'])]
    assert len({r['card'] for r in stage})==1 and read()['timing_block']['status']=='done'
    writecsv(folder/'timing_health.csv',[dict(arm=item['job'][5:],**sample) for item in stage for sample in item['samples']])
    blocks=[];cost={};plans=set()
    for item in stage:
        job=item['job'];run=summary(job);cfg=run['config'];plans.add(cfg['identity']['plan_sha256'])
        trace=lines(RUNS/job/'metrics.jsonl');assert len(trace)==16
        for b in range(4):
            steps=trace[4*b:4*b+4];sec=sum(x['update_seconds'] for x in steps);n=sum(x['step_targets'] for x in steps)
            blocks.append(dict(arm=job[5:],mode=cfg['mode'],lam=cfg['lam'],gpu=cfg['gpu'],block=b,
                warmup=b==0,targets=n,seconds=sec,per_step=sec/4,targets_per_s=n/sec,
                peak_GiB=run['peak_memory_GiB'],cache=cfg['cache_gold'],reference=cfg['reference_forward']))
        ws=blocks[-3:];s=sum(r['seconds'] for r in ws);n=sum(r['targets'] for r in ws)
        cost[job[5:]]=dict(arm=job[5:],step=s/12,sd=SD(r['per_step'] for r in ws),tps=n/s,
                            peak=run['peak_memory_GiB'],seconds_all=item['seconds'])
    assert len(plans)==1 and all(len({r['targets'] for r in blocks if r['block']==k})==1 for k in range(4))
    a,p=cost['consumer'],cost['producer']
    for k in [1,3]:
        sec=a['step']+p['step']/k
        cost[f'A{k}']=dict(arm=f'A{k}',step=sec,sd='',tps=a['tps']*a['step']/sec,
                          peak=max(a['peak'],p['peak']),seconds_all=a['seconds_all']+p['seconds_all']/k)
    for r in cost.values():r['relative_to_ce']=r['step']/cost['pure_ce']['step']
    writecsv(folder/'timing_blocks.csv',blocks);writecsv(folder/'timing.csv',list(cost.values()))
    return cost

def diagnostic_table(folder):
    if read().get('diagnostics',{}).get('status')!='done':return []
    data=lines(OUT/'diagnostics.jsonl');res=[];ends=[]
    assert len(data)==2048
    for t in ('smol','samsum'):
        for m in ('start','ce','current','gate'):
            block=[r for r in data if (r['task'],r['method'])==(t,m)]
            assert [r['doc'] for r in block]==list(range(256))
            assert all(0<=r['l1']<=r['keep_l1']+1e-5 and r['keep_l1']<=2*r['teacher_weight']+1e-5 for r in block)
            n=sum(r['n'] for r in block);rec=dict(task=t,method=m,docs=len(block),targets=n)
            for k in ['off','gap','weight','teacher_weight','l1','keep_l1','slope','negative','positive']:
                rec[k]=sum(r[k] for r in block)/n
                rec['doc_'+k]=MEAN(r[k]/r['n'] for r in block)
            rec['active_count']=sum(int(r['off']) for r in block)
            rec['negative_count']=sum(int(r['negative']) for r in block)
            rec['negative_given_active']=rec['negative_count']/rec['active_count']
            assert rec['negative']+rec['positive']<=rec['off']+1e-9
            for name,prefix in [(m,''),('teacher','teacher_')]:
                content=sum(r[prefix+'content'] for r in block)
                end=sum(r[prefix+'end'] for r in block)
                row=dict(task=t,method=name,targets=n,docs=len(block),content_nll=content/(n-len(block)),
                    end_nll=end/len(block),nll=(content+end)/n,top1=MEAN(r[prefix+'top'] for r in block),
                    median_end_rank=st.median(r[prefix+'rank'] for r in block))
                if name!='teacher' or m=='start':ends.append(row)
                else:
                    prev=next(x for x in ends if x['task']==t and x['method']=='teacher')
                    assert abs(prev['nll']-row['nll'])<1e-5
            res.append(rec)
    writecsv(folder/'diagnostics.csv',res)
    writecsv(folder/'end_token_dev.csv',ends)
    stop=load(OUT/'teacher_stop_probe.json')
    assert [(s['doc'],s['cache']) for s in stop]==[(i,c) for i in range(4) for c in (True,False)]
    writecsv(folder/'stop_probe.csv',stop)
    return res
