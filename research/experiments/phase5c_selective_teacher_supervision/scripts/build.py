"""Build on the workstation, never on a training host; check each PDF page."""
import argparse,json,os,re,shutil,subprocess,sys
import fitz
from evidence import EXP,ROOT,OUT,HERE,PAPER,sha

def main():
    p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group()
    m.add_argument('--primary',action='store_true');m.add_argument('--interim',action='store_true');args=p.parse_args()
    interim=args.interim;name='paper_draft' if interim else 'paper_final'
    folder=OUT/name;folder.mkdir(exist_ok=True)
    subprocess.run([sys.executable,'-B',str(HERE/'paper.py'),*sys.argv[1:]],check=True)
    with (folder/'compile.txt').open('w') as stream:
        subprocess.run(['latexmk','-pdf','-interaction=nonstopmode','-halt-on-error','-outdir='+str(folder),'main.tex'],
                       cwd=PAPER,check=True,stdout=stream,stderr=subprocess.STDOUT)
    log=(folder/'main.log').read_text(errors='replace')
    bad=[s for s in log.splitlines() if re.search(r'Overfull|undefined|Warning:|multiply defined|Missing character|^!',s)]
    assert not bad,bad
    assert not re.search(r'Warning--|error message', (folder/'main.blg').read_text())
    pdf=folder/'main.pdf';doc=fitz.open(pdf);pages=[]
    assert 9<=len(doc)<=16,len(doc)
    for i,page in enumerate(doc,1):
        text=page.get_text();blocks=page.get_text('blocks');assert len(text)>130
        assert '??' not in text and '\ufffd' not in text
        assert all(page.rect.contains(fitz.Rect(*b[:4])) for b in blocks)
        pix=page.get_pixmap(matrix=fitz.Matrix(1.5,1.5),alpha=False)
        pix.save(folder/f'page-{i:02}.png')
        pages.append({'page':i,'characters':len(text),'blocks':len(blocks),'tables':text.count('Table ')})
    assert ('interim report' in doc[0].get_text())==interim
    to=EXP/('interim' if interim else 'results')
    check=dict(stage='interim' if interim else 'primary' if args.primary else 'full',pages=pages,pdf_sha256=sha(pdf),
               inspection='Automated page renders, text bounds and cross-references. Not a human sign-off.',
               underfull=log.count('Underfull'),references=(folder/'main.bbl').read_text().count('\\bibitem'))
    (to/'pdf_qa.json').write_text(json.dumps(check,indent=2)+'\n')
    shutil.copyfile(pdf,PAPER/('interim.pdf' if interim else 'main.pdf'))
    print(pdf,len(pages),check['references'])

if __name__=='__main__':main()
