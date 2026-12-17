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
        # Stand-ins exist only in this temporary compilation, never in the ledger, PDF deliverable or results.
        shutil.copytree(evidence.PAPER/'figures',p/'figures')
        numbers=paper.TABLES/'numbers.tex'
        numbers.write_text(numbers.read_text().replace(r'\diagnosticfalse',r'\diagnostictrue'))
        d=[dict(task=t,method=m,off=.9,gap=-.2,weight=.1,l1=.02,keep_l1=.05,
            negative_given_active=.8,active_count=10000,negative_count=8000)
            for t in paper.TASK for m in ('start','ce','current','gate')]
        paper.diagnostic_inputs(d)
        class Widths:
            rows={('samsum','teacher',42):dict(gen_docs=801,truncated=1,rougeL=.1)}
        evidence.writecsv(p/'stop_probe.csv',[dict(cache=k,ended=False) for k in [True,False]*4])
        evidence.writecsv(p/'end_token_dev.csv',[dict(task='samsum',method=m,top1=1.) for m in ['ce','teacher']])
        pair=[dict(teacher_dev_nll=.8,gate_minus_current_nll=-.001,current_minus_gate_rouge=-.001)]*4
        paper.render_supplement(Widths(),p,pair)
        subprocess.run(['latexmk','-interaction=nonstopmode','-halt-on-error','-pdf','main.tex'],cwd=p,stdout=subprocess.DEVNULL,check=True)
        log=(p/'main.log').read_text(errors='replace')
        print([r for r in log.splitlines() if re.search('Warning|Overfull|Underfull|pages,',r)])
        assert not re.search('Warning|Overfull',log)

if __name__=='__main__':main()
