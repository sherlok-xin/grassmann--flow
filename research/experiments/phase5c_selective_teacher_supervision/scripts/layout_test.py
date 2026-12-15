"""Dry-run the largest table layout in a temporary tree only. No real new scores."""
import tempfile,shutil,subprocess,re
from pathlib import Path
import paper,evidence

def main():
    with tempfile.TemporaryDirectory(prefix='phase5c-layout-') as temp:
        p=Path(temp);paper.TABLES=p/'tables';paper.TABLES.mkdir()
        for f in evidence.PAPER.iterdir():
            if f.suffix in ('.cls','.bst','.sty','.bib','.tex'):shutil.copyfile(f,p/f.name)
        for f in evidence.TABLES.glob('*.tex'):shutil.copyfile(f,paper.TABLES/f.name)
        # Exercise the actual render branch with text-width surrogates. No CSV or ledger writes.
        class Mock:
            def __init__(self):
                import numpy as np
                self.np=np;self.ids=['smol','samsum'];self.rows={}
                for t in self.ids:
                    for m in ['teacher','start','keep_mass','ce','current']:self.rows[t,m,42]={'test_nll':1,'dev_nll':1,'teacher_dev_nll':1,'s0_dev_nll':1}
            def methods(self,t):return ['ce','kd','A','atkd','gate','aekt','current','keep_mass'] if t=='smol' else ['ce','kd','current','gate','aekt','keep_mass']
            def pair(self,*args):return [dict(nll_gain=-.01,sample_sd=.01,better_nll=0,delta_rouge=-.01,lower_doc_ci=-.02,upper_doc_ci=.01)]*4
            def array(self,*args):return self.np.ones(3)*100
        base=paper.load
        def sample(path):
            if path.name=='promotion.json':return dict(promote=True,smold42_current_minus_keep=.1)
            if path.name in ['smol_confirmation.json','samsum_confirmation.json','smol_screen.json','samsum_screen.json']:
                t=path.name.split('_')[0]
                return dict(mode='aekt',lam=.25,scores={f'{t}_short_{m}_{j}':1 for m in ('aekt','dkd') for j in [25,100]},short_targets=250000,full42_dev=1)
            return base(path)
        paper.load=sample;e=Mock()
        c={n:dict(step=3.1,sd=.01,tps=130,peak=16.,relative_to_ce=1.) for n in
           ['pure_ce','kd','current','gate','atkd','producer','consumer','aekt_25','dkd_100','keep_mass','A1','A3']}
        d=[dict(task='samsum',method='current',off=.1,gap=.01,weight=.1,l1=.01,keep_l1=.01)]*6
        paper.primary(e);paper.screen(True);paper.timing_table(c);paper.macros(e,True,c,d);paper.interpretation(e,c,d)
        subprocess.run(['latexmk','-interaction=nonstopmode','-halt-on-error','-pdf','main.tex'],cwd=p,stdout=subprocess.DEVNULL,check=True)
        log=(p/'main.log').read_text(errors='replace')
        print([r for r in log.splitlines() if re.search('Warning|Overfull|Underfull|pages,',r)])
        assert not re.search('Warning|Overfull',log)

if __name__=='__main__':main()
