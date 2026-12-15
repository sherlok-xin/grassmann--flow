"""Keep the full microbenchmark on ONE idle card in ONE charged block."""
import argparse,json,os,subprocess,sys,time
from budget import Budget,HERE,OUT,idle
from jobs import timing,promotion,summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',type=int,required=True);p.add_argument('--max-hours',type=float,required=True);a=p.parse_args()
    card=subprocess.check_output(['nvidia-smi',f'--id={a.gpu}','--query-gpu=uuid,name,driver_version','--format=csv,noheader'],text=True).strip()
    with Budget('timing_block',a.gpu,a.max_hours) as b:
        with (OUT/'timing_windows.jsonl').open('x') as f:
            identity=None
            for job,h,opts,script,_ in timing(promotion()):
                b.check()
                # A released card can still be above the admission temperature.
                # Wait within the same allocation and never switch to another card.
                cooling=time.time()
                while not idle(a.gpu):
                    b.check()
                    if time.time()-cooling>120:raise RuntimeError('card unavailable between stages')
                    time.sleep(5)
                start=time.time()
                with (OUT/'logs'/f'{job}.log').open('x') as log:
                    subprocess.run([sys.executable,'-u',str(HERE/script),'--gpu',str(a.gpu),'--max-hours',str(a.max_hours),*map(str,opts)],
                                   stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(h*3600,b.deadline-start-20))
                s=summary(job);c=s['config'];assert s['steps']==16 and c['gpu']==a.gpu and c['snapshot_device']=='cuda'
                if identity is None:identity=c['identity']
                assert c['identity']==identity
                if job=='time_pure_ce':assert c['mode']=='ce' and not c['cache_gold'] and not c['teacher_run'] and c['reference_forward']=='none'
                print(json.dumps(dict(job=job,card=card,seconds=time.time()-start)),file=f,flush=True)

if __name__=='__main__':main()
