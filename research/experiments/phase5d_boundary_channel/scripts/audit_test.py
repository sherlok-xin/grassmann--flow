"""Post-lock, fixed gold-prefix accounting and a separate 128-document decoding panel."""
from channel import *
import csv
import gc

def sources(task,seed):
    def table(file):
        with (C/'results'/file).open() as f:return list(csv.DictReader(f))
    index={r['run']:r for r in table('evidence_index.csv')}
    rows=[r for r in table('results_multiseed.csv') if r['task']==task and r['seed']==str(seed)
          and r['method'] in ('ce','kd','current','gate')]
    assert len(rows)==4 and len({r['method'] for r in rows})==4
    for r in rows:
        name=r['run']
        root='phase5' if name.startswith('qwen_') else 'phase5b' if name.startswith('current_s') else 'phase5c'
        path=ROOT/'outputs'/root/'modern_runs'/name/'best.pt'
        yield r,index[name],path

def previous(task,seed,d,docs,guard,folder):
    import torch
    from transformers import AutoModelForCausalLM
    net=AutoModelForCausalLM.from_pretrained(base_path('0.6'),torch_dtype=torch.float32,
        attn_implementation='sdpa',local_files_only=True).cuda().eval().requires_grad_(False)
    results={}
    for r,idx,path in sources(task,seed):
        assert sha(path)==idx['checkpoint_sha256']
        net.load_state_dict(torch.load(path,map_location='cpu',weights_only=True),strict=True)
        batch=collect(net,d,len(docs),guard,False)
        info,data=summarize(batch,None,None)['original']
        assert abs(info['total']-float(r['test_nll']))<5e-4
        file=ROOT/idx['evaluation']/'test_nll_documents.json'
        assert sha(file)==idx['nll_sha256']
        old=load(file)
        assert [x['document_hash'] for x in old]==[x['document_hash'] for x in docs]
        assert batch[3]==[x['targets'] for x in old]
        err=np.max(np.abs(data[:,0]-[x['nll_sum'] for x in old])/np.array(batch[3]))
        info.update(original=float(r['test_nll']),max_doc_error=float(err),weight_sha256=idx['checkpoint_sha256'])
        method=r['method'];results[method]=info
        save_table(folder/f'{method}.npz',{method:(info,data)},batch,docs)
        print(method,info,flush=True)
        del batch;gc.collect()
    return results

def decode(net,d,docs,vec,scalar,guard,folder):
    import torch
    from transformers import AutoTokenizer
    from rouge_score import rouge_scorer
    scorer=rouge_scorer.RougeScorer(['rougeL'],use_stemmer=True)
    tok=AutoTokenizer.from_pretrained(base_path('1.7'),local_files_only=True)
    assert tok.eos_token_id==NATIVE
    def swap(_module,_args,z):
        z[...,[NATIVE,E]]=z[...,[E,NATIVE]]
        return z
    bias=torch.zeros_like(vec);bias[-1]=scalar
    net.config.use_cache=True
    for mode in ('original','swap','bias','row'):
        h=None
        if mode=='swap':h=net.get_output_embeddings().register_forward_hook(swap)
        if mode in ('bias','row'):h=install(net,vec if mode=='row' else bias)
        try:
            with (folder/(mode+'.jsonl')).open('x') as f,torch.inference_mode():
                for i,doc in enumerate(docs[:128]):
                    guard.check();k=doc['prompt_length']
                    x=torch.as_tensor(d['input_ids'][i:i+1,:k],device='cuda',dtype=torch.long)
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        ids=net.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,
                            num_beams=1,max_new_tokens=128,eos_token_id=[E,NATIVE],pad_token_id=tok.pad_token_id)
                    g=ids[0,k:].tolist();ended=g[-1] in (E,NATIVE)
                    text=tok.decode(g,skip_special_tokens=True).strip()
                    score=scorer.score(doc['reference_response'],text)['rougeL'].fmeasure
                    print(json.dumps(dict(document_hash=doc['document_hash'],prediction=text,rougeL=score,
                        length=len(g)-int(ended),empty=not text,truncated=len(g)==128 and not ended,ids=g),
                        ensure_ascii=False),file=f,flush=True)
                    if (i+1)%32==0:print('decode',mode,i+1,flush=True)
        finally:
            if h is not None:h.remove()

def test():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int,required=True)
    p.add_argument('--max-hours',type=float,required=True)
    p.add_argument('--task',choices=('smol','samsum'),required=True)
    p.add_argument('--seed',type=int,choices=(42,123,456))
    a=p.parse_args()
    lock=load(D/'student_lock.json')
    assert lock['teacher_gate_sha256']==sha(D/'teacher_gate.json')
    assert lock['parent_sha256']==sha(C/'modern_test_lock.json')
    torch=setup(a.gpu)
    with budget.Budget(os.environ['P5C_JOB'],a.gpu,a.max_hours) as guard:
        d,docs,manifest=split(a.task,'test')
        folder=OUT/os.environ['P5C_JOB'];folder.mkdir(exist_ok=False)
        if a.seed:
            info=previous(a.task,a.seed,d,docs,guard,folder)
        else:
            net,digest=teacher(a.task)
            gate=load(D/'teacher_gate.json')[a.task]
            assert gate['teacher']==digest and gate['source']==sha(HERE/'channel.py')
            path=OUT/f'fit_{a.task}/offset.pt'
            assert gate['row_sha256']==sha(path)
            vec=torch.load(path,map_location='cuda',weights_only=True)
            scalar=gate['fit']['scalar']
            batch=collect(net,d,len(docs),guard,True)
            values=summarize(batch,vec,scalar)
            info=save_table(folder/'teacher.npz',values,batch,docs)
            print('teacher',info,flush=True)
            del batch,values
            decode(net,d,docs,vec,scalar,guard,folder)
        freeze(folder/'summary.json',dict(task=a.task,seed=a.seed,results=info,
               test_sha256=manifest,lock_sha256=sha(D/'student_lock.json')))

if __name__=='__main__':test()
