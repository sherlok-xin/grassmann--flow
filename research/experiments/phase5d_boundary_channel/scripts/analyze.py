"""No model execution. Preserve exact published totals; recomputation only for decomposition."""
import csv, functools
import numpy as np
from meter import *
from dispatch import test_jobs
from audit_test import sources

TASKS=('smol','samsum')
SEEDS=(42,123,456)
VARIANTS=('original','swap','bias','row')
RES=D/'results'
PAPER=ROOT/'论文投稿/conference_phase5d'

def table(file):
    with file.open() as f:return list(csv.DictReader(f))

def publish(file,rows):
    assert rows and all(isinstance(x,dict) for x in rows)
    file.parent.mkdir(parents=True,exist_ok=True)
    with file.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)),lineterminator='\n')
        w.writeheader();w.writerows(rows)

def check(a,b,atol=1e-6):
    assert np.allclose(a,b,atol=atol,rtol=0),(a,b)

def parts(values,n):
    assert len(values)==len(n) and (n>1).all() and np.isfinite(values).all()
    tot,cont,end,haz,cond=values[:,:5].sum(0)
    nt=n.sum();k=len(n)
    check([cont+end,haz+cond],[tot,tot],.003)
    return dict(documents=k,targets=nt,total=tot/nt,nonfinal=cont/(nt-k),marker=end/k,
                hazard=haz/nt,conditional=cond/(nt-k),nonfinal_share=cont/nt,marker_share=end/nt)

@functools.lru_cache(maxsize=3)
def draws(n):
    return np.random.default_rng(20261218).integers(n,size=(2000,n),dtype=np.int32)

def interval(x,den=None):
    x=np.asarray(x);ix=draws(len(x))
    v=x[ix].sum(1)
    v/=len(x) if den is None else np.asarray(den)[ix].sum(1)
    return np.percentile(v,[2.5,97.5])

def generation(file,ids):
    rows=list(map(json.loads,file.read_text().splitlines()))
    assert ids[:len(rows)].tolist()==[r['document_hash'] for r in rows]
    v=np.array([r['rougeL'] for r in rows])
    assert ((0<=v)&(v<=1)).all()
    info=dict(generated=len(rows),rougeL=v.mean())
    if all('ids' in r and 'length' in r for r in rows):
        for k in ('length','empty','truncated'):
            info[k]=np.mean([r[k] for r in rows])
    return v,info

def panel(task,split):
    path=OUT/f'fit_{task}' if split=='dev' else OUT/f'teacher_{task}'
    expected=load(D/'teacher_gate.json')[task]
    if split=='test':
        summary=load(path/'summary.json')
        assert summary['lock_sha256']==sha(D/'student_lock.json')
        metrics=summary['results']
    else:
        assert expected==load(path/'summary.json')
        metrics=expected['dev']
    with np.load(path/('dev.npz' if split=='dev' else 'teacher.npz')) as f:
        ids,n=f['ids'],f['lengths']
        assert len(set(ids))==len(ids)
        data={v:f[v] for v in VARIANTS}
    rows=[];gen={};paired=[]
    for v,x in data.items():
        p=parts(x,n);m=metrics[v]
        for a,b in [('total','total'),('marker','end'),('nonfinal','content'),('hazard','hazard'),
                    ('conditional','conditional'),('documents','documents'),('targets','targets')]:
            check(p[a],m[b])
        if v in ('bias','row'):check(x[:,4],data['original'][:,4],2e-4)
        info=dict(task=task,split=split,variant=v,**p,top1=m['end_top1'],early_mass=m['avg_early_mass'])
        if split=='test':
            gen[v],extra=generation(path/(v+'.jsonl'),ids)
            assert extra['generated']==128
            info.update(extra)
        rows.append(info)
    for ref,v in [('original','swap'),('original','bias'),('original','row'),('bias','row')]:
        d=data[ref][:,0]-data[v][:,0];lo,hi=interval(d,n)
        r=dict(task=task,split=split,reference=ref,variant=v,gain=d.sum()/n.sum(),lo=lo,hi=hi)
        if gen:
            delta=gen[v]-gen[ref];l,u=interval(delta)
            r.update(delta_RL=delta.mean(),RL_lo=l,RL_hi=u)
        paired.append(r)
    return rows,paired,ids,n,data

def dev():
    devrows=[];intervals=[];bounds=[]
    rows=table(C/'results/results_multiseed.csv')
    audit=load(D/'head_audit.json')
    k=next(r['multiplicity'] for r in audit if r['width']==2048)
    for t in TASKS:
        a,b,*_=panel(t,'dev')
        devrows.extend(a);intervals.extend(b)
        orig,swap,bias,row=a
        p=orig['documents']/orig['targets']
        base=np.mean([float(x['dev_nll']) for x in rows if x['task']==t and x['method']=='ce'])
        bounds.append(dict(task=t,end_fraction=p,ce_dev=base,old_gap=orig['total']-base,
            row_gap=row['total']-base,min_marker_contribution=p*np.log(k),
            conditional_bound=orig['conditional']*(1-p)+p*np.log(k),
            bias_recovery=(orig['total']-bias['total'])/(orig['total']-row['total']),
            offset=load(D/'teacher_gate.json')[t]['fit']['scalar']))
    publish(RES/'teacher_dev.csv',devrows)
    publish(RES/'dev_pairs.csv',intervals)
    publish(RES/'bound.csv',bounds)

def student_rows(task,ids,n,lock):
    # Align document order with the full fixed teacher panel before forming any contrast.
    rows=[];scores={};runs=[]
    def record(folder,meta,totals,breakdown,index):
        ge=folder/'generations.jsonl';nf=folder/'test_nll_documents.json'
        assert sha(ge)==index['generation_sha256'] and sha(nf)==index['nll_sha256']
        docs=load(nf)
        assert ids.tolist()==[r['document_hash'] for r in docs]
        assert n.tolist()==[r['targets'] for r in docs]
        per_doc=np.asarray([r['nll_sum'] for r in docs])
        rouge,g=generation(ge,ids)
        assert len(rouge)==(512 if task=='smol' else len(ids))
        check(rouge.mean(),float(totals['rougeL']))
        check(per_doc.sum()/n.sum(),float(totals['test_nll']))
        p=parts(breakdown,n);check(p['total'],float(totals['test_nll']),5e-4)
        key=(meta['teacher'],meta['method'],meta['seed'])
        assert key not in scores
        scores[key]=(per_doc,rouge,breakdown[:,:5])
        rows.append(dict(task=task,**meta,nll=float(totals['test_nll']),**g,**p))
        runs.append(dict(run=meta['run'],generation_sha256=sha(ge),nll_sha256=sha(nf),
                         checkpoint_sha256=index['checkpoint_sha256'],evaluation=str(folder.relative_to(ROOT))))
    for s in SEEDS:
        path=OUT/f'prev_{task}_{s}'
        old=load(path/'summary.json')
        assert old['lock_sha256']==sha(D/'student_lock.json')
        for r,index,_ in sources(task,s):
            method=r['method']
            with np.load(path/f'{method}.npz') as a:
                assert np.array_equal(a['ids'],ids) and np.array_equal(a['lengths'],n)
                data=a[method]
            assert old['results'][method]['weight_sha256']==index['checkpoint_sha256']
            meta=dict(method=method,seed=s,teacher='original' if method!='ce' else 'none',
                      run=r['run'],step=r['selected_step'],dev_nll=r['dev_nll'],gpu_h=r['training_h'],
                      clip=r['clip_fraction'],preclip=r['preclip_norm_mean'],update=r['update_norm_mean'],
                      nonfinite=r['nonfinite_fraction'],warning=r['warning'])
            record(ROOT/index['evaluation'],meta,r,data,index)
    for name,pick in lock['selection'].items():
        train=RUNS/name
        if not name.startswith('fixed_'+task+'_'):continue
        r=load(train/'summary.json')
        assert sha(train/'summary.json')==pick['summary_sha256']
        cfg=r['config']
        assert cfg['identity']==load(OLD/f"modern_runs/{task}_gate_{cfg['seed']}/config.json")['identity']
        folder=OUT/'modern_evaluation'/(name+'_best')
        e=load(folder/'summary.json')
        assert e['test_lock_sha256']==sha(D/'student_lock.json')
        assert e['checkpoint_sha256']==r['selected_sha256']==lock['checkpoints'][name+'/best.pt']
        index=dict(generation_sha256=sha(folder/'generations.jsonl'),nll_sha256=sha(folder/'test_nll_documents.json'),
                   checkpoint_sha256=e['checkpoint_sha256'])
        data=np.asarray([[doc[k] for k in ('nll_sum','content','end','hazard','conditional')]
                         for doc in load(folder/'test_nll_documents.json')])
        meta=dict(method=cfg['mode'],seed=cfg['seed'],teacher='row',run=name,step=r['selected_step'],
                  dev_nll=r['selected_dev_nll'],gpu_h=budget.read()[name]['charge']/3600,
                  clip=r['clip_fraction'],preclip=r['preclip_norm_mean'],update=r['update_norm_mean'],
                  nonfinite=r['nonfinite_fraction'],warning=r['warning'])
        record(folder,meta,e,data,index)
    return rows,scores,runs

def contrasts(task,scores,n,teacher,breakdown=None):
    results=[]
    def add(label,seeds,terms):
        # Positive = lower NLL and higher RL for the treatment. No reference rounding.
        values=[]
        for s in seeds:
            def arr(i):return sum(c*scores[(a,b,s)][i] for c,a,b in terms)
            values.append((arr(0),-arr(1),arr(2)[:,:5]))
        def one(seed,triplet):
            l,r,b=triplet
            return dict(task=task,contrast=label,seed=seed,n_seeds=len(seeds) if seed=='mean' else 1,
                        gain=l.sum()/n.sum(),delta_RL=r.mean(),nonfinal_part=b[:,1].sum()/n.sum(),
                        marker_part=b[:,2].sum()/n.sum(),hazard_part=b[:,3].sum()/n.sum(),
                        conditional_part=b[:,4].sum()/n.sum())
        individual=[one(s,v) for s,v in zip(seeds,values)]
        results.extend(individual)
        avg=tuple(np.mean(a,axis=0) for a in zip(*values))
        q=one('mean',avg)
        if breakdown is not None:
            # Secondary analysis. Keep the archived full-loss contrast as primary.
            # Both decompositions have the same denominator, including final tokens.
            for field,j in [('nonfinal_part',1),('marker_part',2),('hazard_part',3),('conditional_part',4)]:
                x=np.asarray([v[field] for v in individual])
                lo,hi=interval(avg[2][:,j],n)
                breakdown.append(dict(task=task,contrast=label,part=field,n_seeds=len(x),
                    documents=len(n),targets=n.sum(),mean=q[field],positive=int((x>0).sum()),
                    sd=x.std(ddof=1) if len(x)>1 else '',lo=lo,hi=hi))
            for v in [*individual,q]:
                check(v['nonfinal_part']+v['marker_part'],v['gain'],1e-6)
                check(v['hazard_part']+v['conditional_part'],v['gain'],1e-6)
        for field,a,den in [('gain',avg[0],n),('delta_RL',avg[1],None)]:
            x=np.array([v[field] for v in individual])
            q[field+'_sd']=x.std(ddof=1) if len(x)>1 else ''
            q[field+'_positive']=int((x>0).sum())
            q[field+'_lo'],q[field+'_hi']=interval(a,den)
        results.append(q)
    def diff(a,b):return [(1,*a),(-1,*b)]
    def shift(m):return diff(('original',m),('row',m))
    def gap(t):return diff((t,'gate'),(t,'current'))
    def minus(a,b):return a+[(-c,t,m) for c,t,m in b]
    for s in SEEDS:
        assert np.array_equal(teacher['original'].shape[:1],scores['none','ce',s][0].shape)
    for t in ('original','row'):
        seeds=[s for s in SEEDS if (t,'gate',s) in scores]
        if not seeds:continue
        add(t+'_gate_minus_current',seeds,gap(t))
        for m in ('kd','gate','current'):
            if (t,m,42) not in scores:continue
            add(t+'_ce_minus_'+m,seeds,diff(('none','ce'),(t,m)))
            if t=='row':add('repair_'+m,seeds,shift(m))
        if t=='row':
            add('change_in_gate_minus_current',seeds,minus(gap(t),gap('original')))
            if (t,'kd',42) in scores:
                for m in ('gate','current'):
                    add('repair_kd_minus_repair_'+m,seeds,minus(shift('kd'),shift(m)))
    return results

def final():
    parent()
    done=load(OUT/'finished.json');lock=load(D/'student_lock.json')
    assert sha(budget.LEDGER)==done['ledger_sha256'] and done['lock_sha256']==sha(D/'student_lock.json')
    receipts=budget.read()
    assert done['test_jobs']==[j[0] for j in test_jobs(lock)]
    assert all(receipts[k]['status']=='done' for k in done['test_jobs'])
    assert not any(v['status']=='running' for v in receipts.values())
    assert min(room())>=0 and done['hours']+39.777550351685946<60
    assert min(receipts[k]['start'] for k in done['test_jobs'])>=max(
        v['end'] for v in receipts.values() if v['category']=='train')
    teachers=[];pairs=[];students=[];effects=[];evidence=[];breakdown=[]
    for task in TASKS:
        a,b,ids,n,data=panel(task,'test')
        teachers.extend(a);pairs.extend(b)
        src=OUT/f'teacher_{task}'
        for v in VARIANTS:
            evidence.append(dict(run=f'teacher_{task}_{v}',generation_sha256=sha(src/(v+'.jsonl')),
                nll_sha256=sha(src/'teacher.npz'),checkpoint_sha256=load(D/'teacher_gate.json')[task]['teacher'],
                evaluation=str(src.relative_to(ROOT))))
        x,sc,index=student_rows(task,ids,n,lock)
        students.extend(x);evidence.extend(index)
        effects+=contrasts(task,sc,n,data,breakdown)
    assert len(students)==24+len(lock['selection'])
    # A separate post-lock diagnostic: never used for training or selection.
    replay=load(OUT/'prefix_audit.json')
    assert [r['task'] for r in replay]==list(TASKS)
    digests={r['run']:r['generation_sha256'] for r in evidence}
    for r in replay:
        for v in VARIANTS:
            assert r['generation_sha256'][v]==digests["teacher_"+r['task']+"_"+v]
            q=r['variants'][v]
            assert q['exact_prefix']==r['docs']==128
            if v in ('row','bias'):
                check(q['own'],next(x['rougeL'] for x in teachers
                      if (x['task'],x['variant'])==(r['task'],v)),1e-12)
    freeze(RES/'prefix_audit.json',replay)
    publish(RES/'teacher_test.csv',teachers)
    publish(RES/'teacher_pairs.csv',pairs)
    publish(RES/'students.csv',students)
    publish(RES/'paired.csv',effects)
    publish(RES/'component_intervals.csv',breakdown)
    publish(RES/'evidence.csv',evidence)
    publish(RES/'budget.csv',[dict(job=k,category=v['category'],gpu=v['gpu'],status=v['status'],
            start=v['start'],end=v['end'],charge_h=v['charge']/3600,code=v['returncode'])
            for k,v in receipts.items()])
    return teachers,pairs,students,effects,done
