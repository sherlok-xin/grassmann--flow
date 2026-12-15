"""Task graph. Only completed jobs release dependencies. No test selection inputs."""
import json
from budget import OUT, HERE, read
RUNS=OUT/'modern_runs'
SEEDS=(42,123,456)
SAM_TEACHER='sam_teacher_r1'
SCREEN=[('aekt',.25),('dkd',.25),('aekt',1.),('dkd',1.)]
def load(p):return json.loads(p.read_text())
def summary(n):return load(RUNS/n/'summary.json')
def completed(n):
    return (RUNS/n/'summary.json').exists() and read().get(n,{}).get('status')=='done' and summary(n)['status']=='COMPLETE'
def args(name,task,mode,seed,n,lam,role='continuation',lr=5e-6,every=None):
    opts=['--task',task,'--name',name,'--role',role,'--mode',mode,'--lam',lam,'--lr',lr,
          '--seed',seed,'--targets',n,'--eval-targets',every or (500000 if task=='smol' else n//2),
          '--snapshot-device','cuda']
    if role=='continuation':
        opts+=['--s0-run',f'qwen_s{seed}_S0' if task=='smol' else f'sam_s0_{seed}']
        if mode!='ce':opts+=['--teacher-run','qwen_teacher_s42' if task=='smol' else SAM_TEACHER]
    return opts

def human_budget():
    p=summary('sam_pilot')
    ok=p['selected_dev_nll']<p['s0_dev_nll'] and not p['nonfinite_fraction']
    return 144000 if ok and p['steady_response_targets_per_second']>=60 else 96000

def screens(task):return [(f'{task}_short_{m}_{int(l*100)}',m,l) for m,l in SCREEN]
def winner(task):
    rows=screens(task)
    if not all(completed(r[0]) for r in rows):return None
    return min(rows,key=lambda r:(summary(r[0])['final_dev_nll'],r[1]!='aekt',r[2]))

def initial():
    yield 'sam_s0_42',.6,args('sam_s0_42','samsum','ce',42,60000,0,'preparation',2e-5,60000)
    yield 'smol_gate_42',3.65,args('smol_gate_42','smol','gate',42,1000000,1)
    if completed('sam_s0_42'):
        yield 'sam_pilot',.45,args('sam_pilot','samsum','ce',42,24000,0)
    yield SAM_TEACHER,2.5,args(SAM_TEACHER,'samsum','ce',42,364161,0,'teacher',2e-4,120000)
    for seed in SEEDS[1:]:
        n=f'sam_s0_{seed}'
        yield n,.65,args(n,'samsum','ce',seed,60000,0,'preparation',2e-5,60000)
    for n,m,l in screens('smol'):
        yield n,1.45,args(n,'smol',m,42,250000,l)
    for seed in SEEDS[1:]:
        n=f'smol_gate_{seed}'
        yield n,3.65,args(n,'smol','gate',seed,1000000,1)
    yield 'smol_keep_mass_42',3.95,args('smol_keep_mass_42','smol','keep_mass',42,1000000,1)

def freeze(name,payload):
    path=HERE.parent/name
    if path.exists():
        if load(path)!=payload:raise ValueError('immutable decision mismatch: '+name)
    else:
        with path.open('x') as f:json.dump(payload,f,indent=2);f.write('\n')
    return payload

def freeze_pilot():
    p=summary('sam_pilot');n=human_budget()
    return freeze('samsum_protocol.json',dict(seed=42,targets=n,every=n//2,short=n//4,
        ce_pilot_initial=p['s0_dev_nll'],ce_pilot_selected=p['selected_dev_nll'],
        pilot_rate=p['steady_response_targets_per_second'],pilot_selected_step=p['selected_step'],
        test_access=False,lr=5e-6,clip=1,temperature=1.,kd_lambda=.25,primary_lambda=1.,
        checkpoint_selection='minimum dev NLL including S0; earliest ties'))

def neighbors(task,n):
    win=winner(task)
    if win is None:return
    short,m,l=win
    payload=dict(task=task,short_targets=n//4,full_targets=n,short_winner=short,mode=m,lam=l,
        scores={k:summary(k)['final_dev_nll'] for k,_,_ in screens(task)},test_access=False)
    freeze(task+'_screen.json',payload)
    first=f'{task}_neighbor_42'
    for seed in SEEDS:
        if seed!=42 and not completed(first):return
        if seed!=42:
            freeze(task+'_confirmation.json',dict(**payload,full42_dev=summary(first)['selected_dev_nll'],
                   selected_step=summary(first)['selected_step'],confirmation_seeds=[123,456]))
        name=f'{task}_neighbor_{seed}'
        yield name,(3.95 if task=='smol' else 1.15),args(name,task,m,seed,n,l)

def base_jobs():
    yield from initial()
    pilot=freeze_pilot() if completed('sam_pilot') else None
    if pilot is not None and completed(SAM_TEACHER):
        n=pilot['targets']
        for name,m,l in screens('samsum'):
            yield name,.55,args(name,'samsum',m,42,n//4,l,every=n//4)
        yield from neighbors('samsum',n)
        for m,l in [('ce',0),('kd',.25),('current',1),('gate',1)]:
            for seed in SEEDS:
                if not completed(f'sam_s0_{seed}'):continue
                name=f'samsum_{m}_{seed}'
                yield name,1.15,args(name,'samsum',m,seed,n,l)
    yield from neighbors('smol',1000000)

def endpoints(promoted=False):
    names=[SAM_TEACHER]+[f'sam_s0_{s}' for s in SEEDS]
    names+=[f'{t}_{m}_{s}' for t,methods in [('smol',['gate','neighbor']),('samsum',['ce','kd','current','neighbor','gate'])] for s in SEEDS for m in methods]
    names+=['smol_keep_mass_42']
    if promoted:names += [f'smol_keep_mass_{s}' for s in SEEDS[1:]]+[f'samsum_keep_mass_{s}' for s in SEEDS]
    return names

def promotion():
    decision=HERE.parent/'promotion.json'
    if decision.exists():return load(decision)['promote']
    if not all(completed(n) for n in endpoints()):return None
    orig=load(OUT.parent/'phase5b/modern_runs/current_s42/summary.json')['selected_dev_nll']
    gain=orig-summary('smol_keep_mass_42')['selected_dev_nll']
    charged=sum(r['charge'] for r in read().values() if r['category']=='train')/3600
    enough=charged+2*3.96+3*1.16<=51.95
    return freeze('promotion.json',dict(smold42_current_minus_keep=gain,dev_margin=.001,
        training_charged_h=charged,budget_allows_full_extension=enough,promote=gain>=.001 and enough,
        test_access=False))['promote']

def training():
    yield from base_jobs()
    if promotion():
        for task in ('smol','samsum'):
            for seed in SEEDS[1:] if task=='smol' else SEEDS:
                name=f'{task}_keep_mass_{seed}'
                yield name,3.95 if task=='smol' else 1.15,args(name,task,'keep_mass',seed,1000000 if task=='smol' else human_budget(),1)

def timing(promote):
    items=[('pure_ce','ce',0),('kd','kd',.25),('current','current',1),('gate','gate',1),
           ('atkd','atkd',.25),('producer','ce',0),('consumer','reference',1)]
    seen=set()
    for t in ('smol','samsum'):
        _,m,l=winner(t)
        if (m,l) not in seen:items.append((f'{m}_{int(l*100)}',m,l));seen.add((m,l))
    if promote:items.append(('keep_mass','keep_mass',1))
    for suffix,m,l in items:
        name='time_'+suffix;opt=args(name,'smol',m,42,1000000,l)+['--smoke-steps',16]
        if suffix=='producer':opt+=['--cache-gold']
        if suffix=='consumer':opt+=['--reference-run','time_producer']
        yield name,.20,opt,'train_modern.py','timing'

def lock_tests(promoted):
    from sys import path
    path.append(str(HERE.parents[1]/'phase5b_lightweight_target_correction/scripts'))
    from prepare_modern import sha
    lock=HERE.parent/'modern_test_lock.json'
    if lock.exists():return load(lock)
    docs={};identities={};teachers={};checks={}
    for n in endpoints(promoted):
        p=summary(n);c=p['config'];task=c['task'];key=(task,c['seed'])
        assert not p['smoke'] and not p['test_evaluated'] and not p['nonfinite_fraction']
        if c['role']=='continuation':
            assert identities.setdefault(key,c['identity'])==c['identity']
            if c['mode']!='ce':assert teachers.setdefault(task,c['teacher_sha256'])==c['teacher_sha256']
        ck='s0.pt' if c['role']=='preparation' else 'best.pt'
        if ck=='best.pt':
            best=min(load(RUNS/n/'selection.json'),key=lambda z:z['dev_nll'])
            assert (best['dev_nll'],best['step'])==(p['selected_dev_nll'],p['selected_step'])
        h=sha(RUNS/n/ck)
        if ck=='best.pt':assert h==p['selected_sha256']
        docs[n+'/'+ck]=h
        checks[n]=dict(task=task,mode=c['mode'],seed=c['seed'],lam=c['lam'],step=p['steps'] if ck=='s0.pt' else p['selected_step'],
            dev_nll=p['final_dev_nll'] if ck=='s0.pt' else p['selected_dev_nll'])
    for s in SEEDS:assert identities[('samsum',s)]['S0_sha256']==docs[f'sam_s0_{s}/s0.pt']
    assert teachers['samsum']==docs[SAM_TEACHER+'/best.pt']
    return freeze('modern_test_lock.json',dict(checkpoints=docs,selection=checks,manifest_sha256={
        'samsum':sha(HERE.parent/'samsum_data.json'),'smol':sha(HERE.parents[1]/'phase5_ce_reference_distillation/modern_data.json')},
        reused_smol='phase5b_lightweight_target_correction/modern_test_lock.json',test_used_for_selection=False))

def queue():
    yield from training()
    promoted=promotion()
    if promoted is None or not all(completed(n) for n in endpoints(promoted)):return
    lock=lock_tests(promoted)
    if read().get('timing_block',{}).get('status') not in ('done','failed'):
        yield 'timing_block',1.50,[],'timing_block.py','timing';return
    for key in lock['checkpoints']:
        n,ck=key.split('/')
        yield 'eval_'+n,.65,['--run',n,'--checkpoint',ck],'evaluate_modern.py','eval'
    receipts=read()
    if all(receipts.get('eval_'+n,{}).get('status')=='done' for n in lock['selection']):
        yield 'diagnostics',.40,[],'diagnostics.py','eval'
