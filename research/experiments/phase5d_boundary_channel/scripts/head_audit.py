"""Read BF16 output-row bytes in chunks. Does not import a model runtime."""
from meter import *
import numpy as np

def inspect(repo,desc):
    base=ROOT/desc['local_dir'];config=load(base/'config.json')
    assert config['tie_word_embeddings'] and config['eos_token_id']==151643
    with (base/'model.safetensors').open('rb') as f:
        start=int.from_bytes(f.read(8),'little')
        meta=json.loads(f.read(start))
        assert 'lm_head.weight' not in meta
        info=meta['model.embed_tokens.weight']
        n,d=info['shape'];assert info['dtype']=='BF16' and n==151936
        offset=start+8+info['data_offsets'][0]
        f.seek(offset+151645*d*2);raw=f.read(2*d);ref=np.frombuffer(raw,dtype='<u2')
        group=[];f.seek(offset)
        for i in range(0,n,2048):
            part=np.frombuffer(f.read(min(2048,n-i)*d*2),dtype='<u2').reshape(-1,d)
            group.extend((i+np.flatnonzero((part==ref).all(1))).tolist())
    assert 151644 in group and 151645 in group and 151643 not in group
    return dict(repo=repo,revision=desc['revision'],vocab=n,width=d,alias_ids=group,
        sha256_row=hashlib.sha256(raw).hexdigest(),multiplicity=len(group),
        marker_ce_floor=float(np.log(len(group))),native_id=151643,record_id=151645)

if __name__=='__main__':
    audit=[inspect(repo,desc) for repo,desc in load(A/'modern_assets.json')['models'].items()]
    freeze(D/'head_audit.json',audit)
    for r in audit:print(r['repo'],r['multiplicity'],min(r['alias_ids']),r['marker_ce_floor'])
