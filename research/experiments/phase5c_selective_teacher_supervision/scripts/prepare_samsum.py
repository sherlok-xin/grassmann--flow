"""SAMSum authors' original split, no model evaluation; keep text outside Git."""
from collections import Counter,defaultdict
import csv,hashlib,json,os,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
sys.path.append(str(HERE.parents[1]/'phase5b_lightweight_target_correction/scripts'))
from prepare_modern import sha,normalized

def main():
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    from transformers import AutoTokenizer
    raw=ROOT/'outputs/phase5c/raw';out=raw.parent/'samsum'
    archive=sha(raw/'corpus.7z')
    assert archive=='a97674c66726f66b98a08ca5e8868fb8af9d4843f2b05c4f839bc5cfe91e8899'
    assets=json.loads((HERE.parents[1]/'phase5_ce_reference_distillation/modern_assets.json').read_text())
    tok,big=[AutoTokenizer.from_pretrained(ROOT/assets['models'][f'Qwen/Qwen3-{size}B-Base']['local_dir'],local_files_only=True) for size in ('0.6','1.7')]
    assert tok.get_vocab()==big.get_vocab() and tok.special_tokens_map==big.special_tokens_map
    end=tok.convert_tokens_to_ids('<|im_end|>');pad=tok.pad_token_id
    seen=set();ids=set();stats={};splits=defaultdict(list);hashes={};cross={}
    for part,dest,csvname in [('test','test','test'),('val','dev','validation'),('train','train','train')]:
        data=json.loads((raw/f'{part}.json').read_text());hashes[part]=sha(raw/f'{part}.json')
        def mapping(rows):return {r['id']:tuple(' '.join(r[k].split()) for k in ['dialogue','summary']) for r in rows}
        mirror=mapping(csv.DictReader((raw/f'{csvname}.csv').open()))
        assert mapping([r for r in data if r['dialogue'].strip()])==mirror
        cross[part]=dict(equal_nonempty_rows=len(mirror),mirror_sha256=sha(raw/f'{csvname}.csv'))
        c=Counter(raw=len(data));print(part,len(data),flush=True)
        for r in data:
            assert r['id'] not in ids;ids.add(r['id'])
            source=r['dialogue'].strip();answer=r['summary'].strip()
            digest=hashlib.sha256(normalized(source).encode()).hexdigest()
            if not source or not answer:c['empty']+=1;continue
            if digest in seen:c['normalized_duplicate']+=1;continue
            seen.add(digest)
            prompt=('<|im_start|>system\nSummarize the dialogue concisely in the third person.<|im_end|>\n'
                    f'<|im_start|>user\n{source}<|im_end|>\n<|im_start|>assistant\n')
            def encode(tokenizer):return [tokenizer.encode(z,add_special_tokens=False) for z in (prompt,answer)]
            a,b=encode(tok);assert [a,b]==encode(big);b+=[end]
            if len(a)+len(b)>512:c['over512']+=1;continue
            if len(b)<4:c['short']+=1;continue
            c['kept']+=1
            rec=dict(row_id=r['id'],document_hash=digest,group_hash=digest,prompt=prompt,
                     reference_response=answer,tokens=a+b,prompt_length=len(a),targets=len(b))
            if dest=='train':
                splits['teacher'].append(rec)
                splits['preparation' if int(digest[:16],16)%4==0 else 'continuation'].append(rec)
            else:splits[dest].append(rec)
        stats[part]=dict(c)
    out.mkdir(exist_ok=False);files={}
    for k,rows in splits.items():
        rows.sort(key=lambda r:r['document_hash'])
        x=np.full((len(rows),512),pad,np.int32);lab=np.full_like(x,-100);att=np.zeros_like(x,np.uint8)
        meta=out/f'{k}.jsonl';path=out/f'{k}.npz'
        with meta.open('x') as f:
            for i,r in enumerate(rows):
                n=len(r['tokens']);u=r['prompt_length'];x[i,:n]=r['tokens'];att[i,:n]=1;lab[i,u:n]=x[i,u:n]
                f.write(json.dumps({j:v for j,v in r.items() if j!='tokens'},ensure_ascii=False)+'\n')
        np.savez(path,input_ids=x,attention_mask=att,labels=lab)
        files[k]=dict(path=str(path.relative_to(ROOT)),sha256=sha(path),records_path=str(meta.relative_to(ROOT)),records_sha256=sha(meta),
                      examples=len(rows),unique_response_targets=int((lab!=-100).sum()))
    manifest=dict(dataset='SAMSum',source='https://arxiv.org/src/1911.12237v2/anc/corpus.7z',archive_sha256=archive,
        license='CC BY-NC-ND 4.0; local research only; never redistribute records',original_split_hashes=hashes,
        mirror='knkarthick/samsum@6b929ff10edec703164e3ddb2e94aae058c9ab5f',equal_by_id_and_whitespace_normalized_pair=cross,
        files=files,filters=stats,sequence_length=512,response_end_token_id=end,pad_token_id=pad,
        dedup='NFKC lowercase word-normalized source, test before dev before train; unique original IDs. Not semantic deduplication.',
        partition='teacher: retained train; preparation: first 64 hash bits mod 4 = 0; continuation: remainder',
        tokenizer='both Qwen tokenizers and example token IDs checked; mask all but response and im_end; no truncation')
    path=HERE.parent/'samsum_data.json'
    if path.exists():assert json.loads(path.read_text())==manifest
    else:path.write_text(json.dumps(manifest,indent=2)+'\n')
    print(stats,{k:r['unique_response_targets'] for k,r in files.items()})

if __name__=='__main__':main()
