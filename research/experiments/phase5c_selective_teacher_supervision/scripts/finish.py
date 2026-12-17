"""One-shot local closeout after the server queue drains. Explicitly guarded Git scope."""
import argparse,fcntl,json,os,subprocess,sys,time
from pathlib import Path
from evidence import EXP, OUT, ROOT, PAPER, HERE, read, load, endpoints, sha

BRANCH='research/phase5c-selective-supervision'
DECISIONS='smol_screen.json smol_confirmation.json samsum_screen.json samsum_confirmation.json promotion.json modern_test_lock.json teacher123_test_lock.json'.split()
TABLE_NAMES='abstract_end checks clip conclusion contrast controls diagnostic effects filter forks generation human legacy matched midpoint numbers optimization overlap samsum screen second slope smol stop timing'.split()
RESULTS='SUMMARY_ZH.md budget.csv diagnostics.csv document_crosswalk.csv end_token_dev.csv evidence_index.csv logit_check.json matched_dev.csv optimization.csv paired_effects.csv pdf_qa.json results_multiseed.csv stop_probe.csv teacher_pair.csv timing.csv timing_blocks.csv timing_health.csv'.split()

def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True,timeout=120,env=dict(os.environ,GIT_TERMINAL_PROMPT='0')).strip()

def guard(base):
    if git('branch','--show-current')!=BRANCH or git('rev-parse','HEAD')!=base:
        raise RuntimeError('Different HEAD or branch. Do not touch the worktree.')
    if git('diff','--cached','--name-only'):raise RuntimeError('Index in use')
    if git('diff','--name-only','HEAD','--',str(EXP),str(PAPER)):
        raise RuntimeError('Research source changed. Review before rendering.')

def ready():
    from followup import PAIR
    from jobs import SAM_TEACHER
    x=read();lock=EXP/'modern_test_lock.json'
    if any(r['status']=='running' for r in x.values()) or not lock.is_file():return False
    if not (OUT/'dispatch.log').read_text().strip().splitlines()[-1].startswith('DRAINED '):return False
    selected=load(lock)['selection'];want=endpoints(load(EXP/'promotion.json')['promote'])
    checks=['timing_block',*want,*PAIR,'diagnostics','teacher_stop_probe','eval_sam_teacher_r1_resume']
    checks+=['eval_'+n for n in want+PAIR if n!=SAM_TEACHER]
    return (set(selected)==set(want) and (EXP/'teacher123_test_lock.json').is_file()
            and x.get('eval_'+SAM_TEACHER,{}).get('status')=='failed'
            and all(x.get(n,{}).get('status')=='done' for n in checks))

def targets():
    names=[EXP/v for v in DECISIONS]+[EXP/'results'/v for v in RESULTS]+[PAPER/'main.pdf',PAPER/'figures/paired.pdf']
    names+=[PAPER/'tables'/(v+'.tex') for v in TABLE_NAMES]
    return names

def finish(base,push):
    if not ready():raise RuntimeError('Not all primary receipts are available')
    guard(base)
    for p in targets():
        if p.resolve()!=p:raise RuntimeError('Not a regular destination: '+str(p))
        if p.exists() and p.name not in DECISIONS and not git('ls-files','--',str(p)):
            raise RuntimeError('Untracked output collision: '+str(p))
    subprocess.run([sys.executable,'-B',str(HERE/'build.py')],cwd=ROOT,check=True,timeout=600)
    paths=targets();expected={str(p.relative_to(ROOT)) for p in paths}
    if not all(p.resolve()==p and p.is_file() and 0<p.stat().st_size<1500000 for p in paths):
        raise RuntimeError('Missing, linked or oversized result')
    assert sha(PAPER/'main.pdf')==load(EXP/'results/pdf_qa.json')['pdf_sha256']
    if not push:return
    ref='refs/heads/'+BRANCH
    if git('ls-remote','personal',ref).split()[0]!=base:raise RuntimeError('Remote moved')
    if git('rev-parse','HEAD')!=base or git('branch','--show-current')!=BRANCH or git('diff','--cached','--name-only'):
        raise RuntimeError('Repository changed while rendering')
    git('add','-f','--',*sorted(expected))
    staged=set(git('-c','core.quotePath=false','diff','--cached','--name-only').splitlines())
    if not staged.issubset(expected) or str((PAPER/'main.pdf').relative_to(ROOT)) not in staged:
        raise RuntimeError('Unexpected index contents')
    git('diff','--cached','--check')
    git('commit','--only','-m','Add independent-teacher sensitivity, decoding recovery and fixed-prefix diagnostics','--',*sorted(staged))
    tip=git('rev-parse','HEAD')
    if git('rev-parse',tip+'^')!=base:raise RuntimeError('Parent changed')
    if set(git('-c','core.quotePath=false','diff','--name-only',base,tip).splitlines())!=staged:raise RuntimeError('Scope mismatch')
    git('push','personal',tip+':'+ref)
    if git('ls-remote','personal',ref).split()[0]!=tip:raise RuntimeError('Remote not verified')
    print('SYNCED',tip,flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['inspect','start','watch','now']);p.add_argument('--base',required=True)
    p.add_argument('--push',action='store_true');a=p.parse_args();guard(a.base)
    if a.action=='inspect':print('ready:',ready(),'tracked source unchanged');return
    if a.action=='start':
        with (OUT/'closeout.log').open('a') as f:
            proc=subprocess.Popen([sys.executable,'-B','-u',str(Path(__file__).resolve()),'watch','--base',a.base,
                *(['--push'] if a.push else [])],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,start_new_session=True,close_fds=True)
        print('closeout PID',proc.pid);return
    with (OUT/'closeout.lock').open('a') as mutex:
        fcntl.flock(mutex,fcntl.LOCK_EX|fcntl.LOCK_NB)
        print('LOCAL CLOSEOUT',os.getpid(),time.time(),a.base,flush=True)
        if a.action=='watch':
            stop=time.monotonic()+18*3600
            while not ready():
                if time.monotonic()>=stop or (OUT/'hold_closeout').exists():
                    print('Stop without write: timeout or local hold');return
                time.sleep(45)
        finish(a.base,a.push)

if __name__=='__main__':main()
