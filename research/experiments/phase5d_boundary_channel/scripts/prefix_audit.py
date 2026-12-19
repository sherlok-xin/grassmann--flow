"""Post-hoc CPU scoring of archived token prefixes only. No model or decoding run."""
from channel import E,NATIVE,base_path,split
from meter import *
import csv
import numpy as np

N=128
VARIANTS=('original','swap','bias','row')
def clean(row):
    ids=row['ids']
    assert len(ids)==row['length']+int(ids[-1] in (E,NATIVE))
    assert not {E,NATIVE}.intersection(ids[:row['length']])
    return ids[:row['length']]

def paired_interval(matrix):
    # Each document supplies both a prefix and a length. Recompute both
    # roles when resampling, excluding each resampled slot only from itself.
    idx=np.random.default_rng(20261218).integers(N,size=(2000,N),dtype=np.int32)
    w=np.array([np.bincount(i,minlength=N) for i in idx],dtype=float)
    diag=w@np.diag(matrix)
    all_pairs=((w@matrix)*w).sum(1)
    delta=diag/N-(all_pairs-diag)/(N*(N-1))
    return np.percentile(delta,[2.5,97.5]).tolist()

def audit(task,tok,scorer,limit):
    _,docs,_=split(task,'test')
    docs=docs[:N]
    with (D/'results/evidence.csv').open() as f:
        evidence={r['run']:r for r in csv.DictReader(f)}
    rows={};digests={}
    for v in VARIANTS:
        path=OUT/f'teacher_{task}/{v}.jsonl'
        digests[v]=sha(path)
        assert digests[v]==evidence[f'teacher_{task}_{v}']['generation_sha256']
        rows[v]=list(map(json.loads,path.read_text().splitlines()))
        assert [r['document_hash'] for r in rows[v]]==[r['document_hash'] for r in docs]
    original=rows['original']
    changes={v:dict(exact_prefix=0,shorter=0,identical_text=0) for v in VARIANTS}
    pr={v:[] for v in VARIANTS}
    matrices={v:np.zeros((N,N)) for v in ('bias','row')}
    for i,doc in enumerate(docs[:limit]):
        ref=doc['reference_response']
        token_ids=clean(original[i]);cache={}
        def score(k):
            if k not in cache:
                text=tok.decode(token_ids[:k],skip_special_tokens=True).strip()
                cache[k]=(text,scorer.score(ref,text)['rougeL'])
            return cache[k]
        for v in VARIANTS:
            r=rows[v][i];k=r['length']
            assert clean(r)==token_ids[:k] and k<=len(token_ids)
            text,value=score(k)
            assert r['prediction']==text and abs(r['rougeL']-value.fmeasure)<1e-12
            pr[v].append([value.precision,value.recall])
            changes[v]['exact_prefix']+=1
            changes[v]['shorter']+=int(k<len(token_ids))
            changes[v]['identical_text']+=int(original[i]['prediction']==text)
            if v in matrices:
                matrices[v][i]=[score(q['length'])[1].fmeasure for q in rows[v]]
                assert abs(matrices[v][i,i]-r['rougeL'])<1e-12
    if limit!=N:return
    for v in VARIANTS:
        precision,recall=np.mean(pr[v],axis=0)
        changes[v].update(precision=float(precision),recall=float(recall))
    for v,mat in matrices.items():
        own=float(np.diag(mat).mean())
        rotated=[mat[np.arange(N),(np.arange(N)+j)%N].mean() for j in range(1,N)]
        other=float(np.mean(rotated))
        assert abs((mat.sum()-mat.trace())/(N*(N-1))-other)<1e-12
        clipped=sum(q['length']>x['length'] for i,x in enumerate(original) for j,q in enumerate(rows[v]) if i!=j)
        changes[v].update(own=own,rotated=other,difference=own-other,
            ci95=paired_interval(mat),length_clamped=clipped,assignments=N*(N-1))
    return dict(task=task,docs=N,generation_sha256=digests,variants=changes,
                same_bias_row_text=sum(a['prediction']==b['prediction'] for a,b in zip(rows['bias'],rows['row'])))

if __name__=='__main__':
    assert sha(D/'student_lock.json')==load(OUT/'finished.json')['lock_sha256']
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    from transformers import AutoTokenizer
    from rouge_score import rouge_scorer
    tok=AutoTokenizer.from_pretrained(base_path('1.7'),local_files_only=True)
    scorer=rouge_scorer.RougeScorer(['rougeL'],use_stemmer=True)
    for task in ('smol','samsum'):audit(task,tok,scorer,2)
    print('replay smoke passed')
    if '--full' in sys.argv:
        results=[audit(t,tok,scorer,N) for t in ('smol','samsum')]
        freeze(OUT/'prefix_audit.json',results)
        print(results)
