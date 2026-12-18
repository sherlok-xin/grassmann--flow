"""One bounded workstation closeout. No GPU access; never push training artifacts or a changed branch."""
from meter import *
import argparse
import subprocess

BRANCH='research/phase5c-selective-supervision'
REF='refs/heads/'+BRANCH
DEST='git@github.com:sherlok-xin/grassmann--flow.git'
PAPER=ROOT/'论文投稿/conference_phase5d'
FILES=[D/'smol_admission.json',D/'student_lock.json',D/'research-state.yaml',PAPER/'main.pdf']
FILES += [D/'results'/v for v in ['teacher_test.csv','teacher_pairs.csv','students.csv','paired.csv',
             'evidence.csv','budget.csv','SUMMARY_ZH.md','pdf_qa.json']]
FILES += [PAPER/'tables'/(v+'.tex') for v in ['transfer','heldout','closing','resources','summary']]
ALLOWED=[str(v.relative_to(ROOT)) for v in FILES]
AUTO=[str(v.relative_to(ROOT)) for v in (D/'smol_admission.json',D/'student_lock.json')]

def git(*args):
    return subprocess.check_output(['git', '-c','core.quotepath=false',*args],cwd=ROOT,
        text=True,timeout=180,env=dict(os.environ,GIT_TERMINAL_PROMPT='0')).strip()

def guard(base):
    parent()
    assert git('branch','--show-current')==BRANCH and git('rev-parse','HEAD')==base
    assert git('remote','get-url','--push','--all','personal')==DEST
    assert not git('diff','--cached','--name-only')
    assert not git('diff','--name-only','HEAD','--',str(D),str(C),str(PAPER),str(PAPER.parent/'conference_phase5c'))
    for path in FILES:
        assert not path.is_symlink() and path.resolve()==path
        if path.exists() and str(path.relative_to(ROOT)) not in AUTO:
            git('ls-files','--error-unmatch','--',str(path))

def push(base,commit):
    assert git('rev-parse','HEAD')==commit and git('rev-parse',commit+'^')==base
    assert git('remote','get-url','--push','--all','personal')==DEST
    changed=set(git('diff','--name-only',base,commit).splitlines())
    assert changed==set(ALLOWED),changed.symmetric_difference(ALLOWED)
    for attempt in range(4):
        try:
            remote=git('ls-remote','personal',REF).split()[0]
            if remote==commit:return
            assert remote==base,'unexpected remote commit; stop without changing remote'
            git('push','personal',commit+':'+REF)
            assert git('ls-remote','personal',REF).split()[0]==commit
            return
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if attempt==3:raise
            time.sleep(120)

def close(base):
    guard(base)
    subprocess.run([sys.executable,'-B','-u',str(HERE/'build.py')],cwd=ROOT,check=True,timeout=1500)
    qa=load(D/'results/pdf_qa.json')
    assert qa['stage']=='locked tests' and qa['sha256']==sha(PAPER/'main.pdf')
    done=load(OUT/'finished.json')
    state=D/'research-state.yaml'
    original=state.read_text()
    assert 'status: paired_students_running' in original
    state.write_text(original.replace('status: paired_students_running','status: evidence_complete_paper_review')+
        f"new_actual_gpu_h: {done['hours']:.9f}\nall_in_actual_gpu_h: {done['hours']+39.777550351685946:.9f}\n"+
        'evaluation: results/SUMMARY_ZH.md\npdf_qa: results/pdf_qa.json\n')
    assert git('branch','--show-current')==BRANCH and git('rev-parse','HEAD')==base
    assert not git('diff','--cached','--name-only')
    assert set(git('diff','--name-only',base,'--',str(D),str(PAPER)).splitlines())<=set(ALLOWED)
    for p in FILES:
        assert p.resolve()==p and p.is_file() and 0<p.stat().st_size<1500000
        if p.suffix!='.pdf':
            assert all(x not in p.read_text() for x in ('"prediction":','"input_ids":','"reference_response":'))
    git('add','-f','--',*ALLOWED)
    assert set(git('diff','--cached','--name-only').splitlines())==set(ALLOWED)
    git('diff','--cached','--check','--',*ALLOWED)
    git('commit','--only','-m','research(phase5d): report locked teacher and paired student tests with final manuscript','--',*ALLOWED)
    commit=git('rev-parse','HEAD')
    print('LOCAL COMMIT',commit,flush=True)
    push(base,commit)
    freeze(OUT/'published.json',dict(base=base,commit=commit,branch=BRANCH,pdf_sha256=qa['sha256'],pages=len(qa['pages'])))
    print('VERIFIED REMOTE',commit,flush=True)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['check','watch']);ap.add_argument('--base',required=True)
    a=ap.parse_args()
    with (OUT/'closeout.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        guard(a.base)
        print('VERIFIED WORKTREE',a.base,flush=True)
        if a.action=='check':return
        end=time.monotonic()+24*3600
        while time.monotonic()<end and not (OUT/'hold').exists():
            if (OUT/'finished.json').is_file():
                # Wait for NFS attribute and directory caches on the workstation.
                done=load(OUT/'finished.json')
                if done['ledger_sha256']==sha(budget.LEDGER) and (D/'student_lock.json').is_file():
                    close(a.base);return
            time.sleep(120)
        print('Held or expired; no publication.',flush=True)

if __name__=='__main__':main()
