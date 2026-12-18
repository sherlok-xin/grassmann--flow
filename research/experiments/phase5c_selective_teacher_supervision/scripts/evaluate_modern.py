"""Final response NLL and fixed greedy ROUGE-L, only after a checksum test lock.

The lock is an explicit artifact of completed development selection. This file
never changes training configuration, selects a checkpoint or trains a model.
"""
import argparse
import json
import os
from pathlib import Path
import time
import sys

ROOT=Path(__file__).resolve().parents[4]
PHASE=Path(__file__).resolve().parents[1]
sys.path.append(str(PHASE.parent/'phase5b_lightweight_target_correction/scripts'))
OLD_PHASE=ROOT/'research/experiments/phase5_ce_reference_distillation'
RECOVERED_NLL='62ea4dd57c1f9d40d50fa4cf5d3f987a9c9c2e5e597ea7a552d2c417eba6c933'
RECOVERED_GEN='c51d21038e4c88fe636eceb783c9d30c7d7e251ff63220dd0f5370247d3e433d'


def main(*,extension=None):
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--run',required=True)
    p.add_argument('--resume-teacher',action='store_true')
    p.add_argument('--checkpoint',choices=['best.pt','s0.pt'],default='best.pt');p.add_argument('--max-hours',type=float,default=.75);a=p.parse_args()
    from budget import idle
    from prepare_modern import sha
    from followup import PAIR, ORIGINAL_LOCK, TEACHER
    lockpath=PHASE/('teacher123_test_lock.json' if a.run in PAIR else 'modern_test_lock.json')
    if extension is not None:
        assert not a.resume_teacher and a.checkpoint=='best.pt' and a.run.startswith('fixed_')
        lockpath=extension.D/'student_lock.json'
    lock=json.loads(lockpath.read_text())
    if a.run in PAIR:
        assert lock['parent_sha256']==sha(PHASE/'modern_test_lock.json')==ORIGINAL_LOCK
        assert lock['teacher_sha256']==TEACHER and set(lock['selection'])==set(PAIR)
    if a.resume_teacher:
        assert (a.run,a.checkpoint)==('sam_teacher_r1','best.pt') and sha(lockpath)==ORIGINAL_LOCK
    key=a.run+'/'+a.checkpoint
    if key not in lock['checkpoints']:raise ValueError('checkpoint is not in the frozen development-selected test lock')
    runs=ROOT/'outputs/phase5c/modern_runs' if extension is None else extension.RUNS
    path=runs/a.run/a.checkpoint
    if sha(path)!=lock['checkpoints'][key]:raise ValueError('checkpoint hash mismatch')
    if not idle(a.gpu):raise RuntimeError('GPU no longer idle')
    os.environ['CUDA_VISIBLE_DEVICES']=str(a.gpu)
    os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import LoraConfig,get_peft_model
    from modern_checks import load_adapter_exact
    from rouge_score import rouge_scorer
    from budget import Budget
    torch.set_num_threads(4)
    out=runs.parent/'modern_evaluation'/(a.run+'_'+a.checkpoint.replace('.pt',''))
    prior=[]
    if a.resume_teacher:
        assert sha(out/'test_nll_documents.json')==RECOVERED_NLL and sha(out/'generations.jsonl')==RECOVERED_GEN
        prior=[json.loads(line) for line in (out/'generations.jsonl').read_text().splitlines()]
        assert len(prior)==376 and not (out/'summary.json').exists()
        out=out.with_name(out.name+'_resume')
    out.mkdir(parents=True,exist_ok=False)
    with Budget('eval_'+out.name,a.gpu,a.max_hours) as budget:
        start=time.monotonic();c=json.loads((runs/a.run/'config.json').read_text())
        manifest=OLD_PHASE/'modern_data.json' if c['task']=='smol' else PHASE/'samsum_data.json'
        if sha(manifest)!=c['data_manifest_sha256'] or sha(manifest)!=lock['manifest_sha256'][c['task']]:raise ValueError('wrong manifest')
        data=json.loads(manifest.read_text());assets=json.loads((OLD_PHASE/'modern_assets.json').read_text())
        ent=data['files']['test']
        if sha(ROOT/ent['path'])!=ent['sha256'] or sha(ROOT/ent['records_path'])!=ent['records_sha256']:
            raise ValueError('test artifact changed')
        with np.load(ROOT/ent['path']) as archive:arrays={k:archive[k] for k in archive.files}
        docs=[json.loads(line) for line in (ROOT/ent['records_path']).read_text().splitlines()]
        repo='Qwen/Qwen3-1.7B-Base' if c['role']=='teacher' else 'Qwen/Qwen3-0.6B-Base'
        use_lora=c['role']=='teacher' or c['student_lora']
        model=AutoModelForCausalLM.from_pretrained(ROOT/assets['models'][repo]['local_dir'],local_files_only=True,
            torch_dtype=torch.bfloat16 if use_lora else torch.float32,attn_implementation='sdpa').cuda()
        weights=torch.load(path,map_location='cpu',weights_only=True)
        if use_lora:
            model=get_peft_model(model,LoraConfig(**c['lora']));load_adapter_exact(model,weights)
        else:model.load_state_dict(weights,strict=True)
        del weights;model.eval().requires_grad_(False);model.config.use_cache=True
        tok=AutoTokenizer.from_pretrained(ROOT/assets['models'][repo]['local_dir'],local_files_only=True)
        if len(docs)!=ent['examples'] or len({r['document_hash'] for r in docs})!=len(docs):raise ValueError('document identity failed')
        rows=[];total=0.;targets=0;nll_start=time.monotonic()
        if a.resume_teacher:
            rows=json.loads((out.parent/'sam_teacher_r1_best/test_nll_documents.json').read_text())
            assert len(rows)==len(docs)==801
            assert [d['document_hash'] for d in docs]==[d['document_hash'] for d in rows]
            assert np.array_equal((arrays['labels'][:,1:]!=-100).sum(1),[r['targets'] for r in rows])
            total=sum(r['nll_sum'] for r in rows);targets=sum(r['targets'] for r in rows)
            assert targets==20696 and np.isfinite(total)
        with torch.inference_mode():
            for i,doc in enumerate([] if a.resume_teacher else docs):
                budget.check();n=int(arrays['attention_mask'][i].sum())
                # Keep the same padded 512 shape and precision as dev evaluation.
                x=torch.tensor(arrays['input_ids'][i:i+1],device='cuda',dtype=torch.long)
                att=torch.tensor(arrays['attention_mask'][i:i+1],device='cuda',dtype=torch.long)
                labels=torch.tensor(arrays['labels'][i:i+1,1:],device='cuda',dtype=torch.long)
                with torch.autocast('cuda',dtype=torch.bfloat16):z=model(input_ids=x,attention_mask=att,use_cache=False).logits
                loss=float(torch.nn.functional.cross_entropy(z[:,:-1].float().reshape(-1,z.size(-1)),labels.reshape(-1),ignore_index=-100,reduction='sum'))
                count=int((labels!=-100).sum());total+=loss;targets+=count
                rows.append(dict(document_hash=doc['document_hash'],nll_sum=loss,targets=count))
                if extension is not None:
                    rows[-1].update(extension.components(z,labels,loss))
        (out/'test_nll_documents.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
        nll_seconds=time.monotonic()-nll_start;generation_start=time.monotonic()
        scorer=rouge_scorer.RougeScorer(['rougeL'],use_stemmer=True);scores=[]
        torch.manual_seed(20261125);torch.cuda.manual_seed_all(20261125)
        lens=[];empties=[];caps=[];stops={data['response_end_token_id'],tok.eos_token_id}
        with (out/'generations.jsonl').open('x') as stream,torch.inference_mode():
            for i,doc in enumerate(docs[:512] if c['task']=='smol' else docs):
                budget.check();k=doc['prompt_length']
                if i<len(prior):
                    item=prior[i];ids=item['ids']
                    assert item['document_hash']==doc['document_hash'] and len(ids)==128 and not stops.intersection(ids)
                    assert item['length']==128 and item['truncated']
                    text=tok.decode(ids,skip_special_tokens=True).strip()
                    assert item['prediction']==text and item['empty']==(not text)
                    assert abs(item['rougeL']-scorer.score(doc['reference_response'],text)['rougeL'].fmeasure)<1e-12
                    lens.append(item['length']);scores.append(item['rougeL']);caps.append(True);empties.append(not text)
                    stream.write(json.dumps(item,ensure_ascii=False)+'\n')
                    continue
                x=torch.tensor(arrays['input_ids'][i:i+1,:k],device='cuda',dtype=torch.long)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    ids=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,num_beams=1,
                        max_new_tokens=128,eos_token_id=[data['response_end_token_id'],tok.eos_token_id],pad_token_id=tok.pad_token_id)
                generated=ids[0,k:].tolist();ended=bool(generated and generated[-1] in stops)
                text=tok.decode(generated,skip_special_tokens=True).strip()
                lens.append(len(generated)-int(ended));empties.append(not text);caps.append(len(generated)==128 and not ended)
                score=scorer.score(doc['reference_response'],text)['rougeL'].fmeasure;scores.append(score)
                stream.write(json.dumps(dict(document_hash=doc['document_hash'],prediction=text,rougeL=score,
                    length=lens[-1],empty=empties[-1],truncated=caps[-1],ids=generated),ensure_ascii=False)+'\n')
        result=dict(run=a.run,checkpoint=a.checkpoint,checkpoint_sha256=lock['checkpoints'][key],test_nll=total/targets,
            response_targets=targets,test_documents=len(rows),rougeL=float(np.mean(scores)),rougeL_scale='0 to 1',
            generation_documents=len(scores),metric='rouge-score 0.1.2 rougeL Fmeasure with Porter stemming',
            decoding='greedy 128 max new tokens; im_end or endoftext stop',
            mean_length=float(np.mean(lens)),empty_rate=float(np.mean(empties)),truncated_rate=float(np.mean(caps)),
            reference_responses='synthetic' if c['task']=='smol' else 'human SAMSum',
            wall_seconds=time.monotonic()-start,nll_seconds=nll_seconds,generation_seconds=time.monotonic()-generation_start,dev_probe=False,training_or_selection_performed=False,test_lock_sha256=sha(lockpath))
        if a.resume_teacher:
            assert len(scores)==len(docs)
            result.update(resumed_prefix=len(prior),prefix_sha256=RECOVERED_GEN,recovered_nll_sha256=RECOVERED_NLL)
        (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':main()
