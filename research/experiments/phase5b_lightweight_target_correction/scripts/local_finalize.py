"""Local-only finite completion watcher: publish compact Phase 5B artifacts.

Never runs on 197; never stages user-dirty project docs, outputs, or old evidence.
"""
import json,os,subprocess,time,socket
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4];PHASE=Path(__file__).resolve().parent.parent

def git(*args,**kw):return subprocess.check_output(['git',*args],cwd=ROOT,text=True,**kw).strip()
def main():
    if str(ROOT)!='/home/xin/fuwuqi/grassmann-flows':raise RuntimeError('Git finalization must run on the local NFS checkout')
    marker=ROOT/'outputs/phase5b/local_finalize_status.json'
    def status(x):marker.write_text(json.dumps(x,indent=2)+'\n')
    status(dict(status='WAITING_FOR_CORE_AND_EVALUATION',hostname=socket.gethostname(),pid=os.getpid()))
    while not (PHASE/'DONE.json').exists():
        if (PHASE/'STOPPED.json').exists():
            status(dict(status='REQUIRES_INSPECTION',stopped=json.loads((PHASE/'STOPPED.json').read_text())));return
        time.sleep(60)
    if git('branch','--show-current')!='research/phase5-ce-reference':raise RuntimeError('Branch changed; refusing to publish')
    if git('diff','--cached','--name-only'):raise RuntimeError('Pre-existing staged changes; refusing mixed commit')
    ledger=json.loads((ROOT/'outputs/phase5b/accounting.json').read_text())
    if any(r['status']!='COMPLETE' for r in ledger['runs'].values()):raise RuntimeError('Non-complete allocations')
    if sum(r['gpu_hours'] for r in ledger['runs'].values())>40:raise RuntimeError('Budget violation')
    files=[]
    for p in PHASE.rglob('*'):
        if p.is_file() and p.suffix in ['.md','.json','.csv','.py'] and '__pycache__' not in p.parts:
            if p.stat().st_size>2_000_000:raise RuntimeError('Noncompact publication artifact: '+str(p))
            files.append(str(p.relative_to(ROOT)))
    subprocess.run(['git','add','--',*files],cwd=ROOT,check=True)
    staged=git('diff','--cached','--name-only').splitlines()
    if any(not p.startswith(str(PHASE.relative_to(ROOT))+'/') for p in staged):raise RuntimeError('Unexpected staged file')
    if staged:subprocess.run(['git','commit','-m','Complete bounded Phase 5B current-target correction and locked evaluation'],cwd=ROOT,check=True)
    sha=git('rev-parse','HEAD')
    env=os.environ.copy();env['GIT_SSH_COMMAND']='ssh -o BatchMode=yes -o ConnectTimeout=20 -o Hostname=ssh.github.com -o HostKeyAlias=github.com -p 443 -o "ProxyCommand=nc -X connect -x 127.0.0.1:7897 %h %p"'
    status(dict(status='COMMITTED_PUSH_PENDING',commit=sha))
    subprocess.run(['git','push','personal','HEAD:refs/heads/research/phase5-ce-reference'],cwd=ROOT,env=env,check=True,timeout=180)
    status(dict(status='COMPLETE_PUSHED_STOP',commit=sha,gpu_hours=sum(r['gpu_hours'] for r in ledger['runs'].values())))
    # Project-owned chronological notes, append only. Leave the user's existing dirty docs unstaged.
    for name in ['project_memory.md','experiment_journal.md']:
        with (ROOT/'docs'/name).open('a') as f:f.write('\n\n### Phase 5B automatically finalized\n\nCore and locked evaluation completed within the 40 GPU-hour cap. Compact reports: research/experiments/phase5b_lightweight_target_correction/. Published commit '+sha+'. No Phase 6 or manuscript modifications. See REPORT.md for measured results and limitations.\n')
if __name__=='__main__':main()
