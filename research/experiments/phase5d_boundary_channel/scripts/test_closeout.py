"""Exercise paired signs, identity, TeX branches and bounds on dev arrays only, under /tmp."""
import tempfile, shutil
import build, paper, analyze
from analyze import *

def test():
    assert not (D/'student_lock.json').exists() or '--offline' in sys.argv
    workspace=Path(tempfile.mkdtemp(prefix='phase5d-identity-'))
    (workspace/'NOT_EVIDENCE').touch()
    target=workspace/PAPER.name
    shutil.copytree(PAPER,target,ignore=shutil.ignore_patterns('main.pdf','transfer.tex','heldout.tex','resources.tex','summary.tex','closing.tex'))
    (workspace/'conference_phase5c').symlink_to(PAPER.parent/'conference_phase5c',target_is_directory=True)
    paper.PAPER=target
    paper.RES=workspace/'checks';paper.RES.mkdir()
    checks=paper.RES
    print('TEMPORARY IDENTITY TEST ONLY:',workspace,flush=True)
    teachers=[];pairs=[];students=[];effects=[]
    for t in TASKS:
        rows,changes,ids,n,data=panel(t,'dev')
        # Same inputs for both sides of every treatment contrast: exactly zero by construction.
        for v in rows:
            teachers.append(dict(v,rougeL=0.,length=0.,truncated=0.,empty=0.))
        for v in changes:pairs.append(dict(v,delta_RL=0.,RL_lo=0.,RL_hi=0.))
        scores={}
        for seed in SEEDS:
            for kind in ('none','original','row'):
                if t=='smol' and kind=='row' and seed!=42:continue
                for method in (('ce',) if kind=='none' else ('gate','current') if t=='smol' and kind=='row' else ('kd','gate','current')):
                    # Student inputs have five columns, archive arrays have eight.
                    a=data['original'][:,:5]
                    scores[kind,method,seed]=(a[:,0],np.zeros(128),a)
                    students.append(dict(task=t,seed=seed,method=method,teacher=kind,
                        nll=rows[0]['total'],nonfinal=rows[0]['nonfinal'],gpu_h=0,rougeL=0,
                        length=0.,truncated=0.,empty=0.,nonfinite=0,clip=1))
        estimates=contrasts(t,scores,n,data)
        assert estimates and all(v['gain']==v['delta_RL']==v['marker_part']==0 for v in estimates)
        effects.extend(estimates)
        # Reducing all Row KD losses gives a positive gain and positive prespecified interactions.
        if t=='samsum':
            for seed in SEEDS:
                key=('row','kd',seed)
                l,r,d=scores[key];scores[key]=(l-.01*n,r+.01,d)
            subset=[v for v in contrasts(t,scores,n,data) if v['contrast'].startswith('repair_kd')]
            for v in subset:
                check(v['gain'],.01);check(v['delta_RL'],.01)
    paper.completed(teachers,pairs,students,effects,dict(hours=0,training_hours=0))
    assert (checks/'SUMMARY_ZH.md').is_file()
    build.compile_pdf(target,workspace/'typeset',True,copy=False)
    print('IDENTITY AND SIGN TEST PASSED. LOCAL QA ONLY.',flush=True)

if __name__=='__main__':test()
