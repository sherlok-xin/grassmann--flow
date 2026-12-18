"""Workstation build. The checked template and original comparison tables stay at their old paths."""
from paper import *
import fitz, re, shutil, subprocess, argparse

def compile_pdf(paper,out,full,copy=True):
    out.mkdir(parents=True,exist_ok=True)
    template=paper.parent/'conference_phase5c'
    # Use only the reviewed parent dependencies. Never write into the archived manuscript.
    assert (template/'svproc.cls').is_file()
    env=dict(os.environ,**{key:f'.:{template}:' for key in ('TEXINPUTS','BSTINPUTS','BIBINPUTS')})
    with (out/'compile.txt').open('w') as f:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error',
                        '-outdir='+str(out),'main.tex'],cwd=paper,env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
    log=(out/'main.log').read_text(errors='replace')
    bad=[s for s in log.splitlines() if re.search('Overfull|undefined|Warning:|multiply defined|Missing character|^!',s)]
    assert not bad,bad
    assert not re.search('Warning--|error message',(out/'main.blg').read_text())
    pdf=out/'main.pdf'
    pages=[];text=''
    with fitz.open(pdf) as doc:
        for i,page in enumerate(doc,1):
            value=page.get_text();text+=value
            assert len(value)>115 and '??' not in value and '\ufffd' not in value
            assert all(page.rect.contains(fitz.Rect(*b[:4])) for b in page.get_text('blocks'))
            pages.append(dict(page=i,chars=len(value)))
        assert 7<=len(pages)<=16 and ('downstream change' in text.lower())==full
    subprocess.run(['pdftoppm','-png','-r','110',str(pdf),str(out/'page')],check=True)
    qa=dict(stage='locked tests' if full else 'development analysis plus original student results',
            pages=pages,sha256=sha(pdf),underfull=log.count('Underfull'),
            references=(out/'main.bbl').read_text().count('\\bibitem'),
            inspection='Rendered all pages. Automated text bounds, references, and log checks; not a human sign-off.')
    if copy:
        shutil.copyfile(pdf,paper/'main.pdf')
        (RES/'pdf_qa.json').write_text(json.dumps(qa,indent=2)+'\n')
    print('checked',len(pages),qa['references'],qa['sha256'],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--development',action='store_true')
    a=p.parse_args()
    if a.development:
        assert not (PAPER/'tables/transfer.tex').exists()
        development()
        subprocess.run([sys.executable,'-B',str(PAPER/'figures/gen_fig_marker.py')],
                       env=dict(os.environ,MPLCONFIGDIR=str(OUT/'mpl')),check=True)
    else:
        from paper import completed
        completed(*final())
    compile_pdf(PAPER,OUT/('review' if a.development else 'final'),not a.development)

if __name__=='__main__':main()
