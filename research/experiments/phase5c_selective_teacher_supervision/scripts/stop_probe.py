"""Teacher-only SAMSum DEV decoding audit; no fitting or decoding choices."""
import argparse,json,os,sys
from budget import HERE,OUT,Budget,idle
from jobs import load,RUNS,SAM_TEACHER
from followup import filehash,ORIGINAL_LOCK

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--gpu',type=int,required=True);p.add_argument('--max-hours',type=float,required=True)
    a=p.parse_args()
    assert idle(a.gpu)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    from peft import LoraConfig,get_peft_model
    sys.path.append(str(HERE.parents[1]/'phase5b_lightweight_target_correction/scripts'))
    from modern_checks import load_adapter_exact
    torch.set_num_threads(4)
    with Budget('teacher_stop_probe',a.gpu,a.max_hours) as budget:
        base=HERE.parents[1]/'phase5_ce_reference_distillation'
        root=HERE.parents[3];folder=RUNS/SAM_TEACHER
        source=HERE.parent/'samsum_data.json';lock=HERE.parent/'modern_test_lock.json'
        assert filehash(lock)==ORIGINAL_LOCK and filehash(source)==load(lock)['manifest_sha256']['samsum']
        assert filehash(folder/'best.pt')==load(lock)['checkpoints'][SAM_TEACHER+'/best.pt']
        meta=load(source)['files']['dev'];archive=root/meta['path'];docs=root/meta['records_path']
        assert filehash(archive)==meta['sha256'] and filehash(docs)==meta['records_sha256']
        with np.load(archive) as ar:prompts=ar['input_ids'][:4]
        rows=list(map(json.loads,docs.read_text().splitlines()))
        assert [d['document_hash'] for d in rows]==sorted({d['document_hash'] for d in rows})
        path=root/load(base/'modern_assets.json')['models']['Qwen/Qwen3-1.7B-Base']['local_dir']
        tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,
            attn_implementation='sdpa',local_files_only=True).cuda()
        model=get_peft_model(model,LoraConfig(**load(folder/'config.json')['lora']))
        load_adapter_exact(model,torch.load(folder/'best.pt',map_location='cpu',weights_only=True))
        model.eval().requires_grad_(False);model.config.use_cache=True
        stops=[load(source)['response_end_token_id'],tok.eos_token_id]
        assert set(stops)=={151645,151643}
        result=[]
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            for i,d in enumerate(rows[:4]):
                k=d['prompt_length'];x=torch.tensor(prompts[i:i+1,:k],device='cuda',dtype=torch.long)
                for cache in (True,False):
                    budget.check()
                    ids=model.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=False,
                        num_beams=1,max_new_tokens=128,eos_token_id=stops,pad_token_id=tok.pad_token_id,
                        use_cache=cache)[0,k:].tolist()
                    if cache:baseline=ids
                    result.append(dict(doc=i,cache=cache,length=len(ids),ended=ids[-1] in stops,
                        unique_tokens=len(set(ids)),same_as_cached=ids==baseline,stop_ids=stops))
        with (OUT/'teacher_stop_probe.json').open('x') as f:json.dump(result,f,indent=2)
        print(result)

if __name__=='__main__':main()
