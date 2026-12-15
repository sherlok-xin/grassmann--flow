"""Keep the full microbenchmark on ONE idle card in ONE charged block."""
import argparse,json,os,subprocess,sys,time,threading
from budget import Budget,HERE,OUT,idle
from jobs import timing,promotion,summary

def sample_card(gpu,stop,samples):
    fields='temperature.gpu,clocks.sm,power.draw,utilization.gpu,clocks_event_reasons.sw_thermal_slowdown,clocks_event_reasons.hw_thermal_slowdown'
    while not stop.is_set():
        try:
            s=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu='+fields,
                '--format=csv,noheader,nounits'],text=True,timeout=4)
            temp,mhz,power,util,sw,hw=map(str.strip,s.strip().split(','))
            samples.append(dict(at=time.time(),temp_C=int(temp),sm_MHz=int(mhz),power_W=float(power),
                utilization=int(util),sw_thermal=sw,hw_thermal=hw))
        except (OSError,ValueError,subprocess.SubprocessError) as ex:
            samples.append(dict(at=time.time(),read_error=type(ex).__name__))
        stop.wait(2.)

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
                samples=[];stop=threading.Event()
                sampler=threading.Thread(target=sample_card,args=(a.gpu,stop,samples),daemon=True)
                sampler.start()
                try:
                    with (OUT/'logs'/f'{job}.log').open('x') as log:
                        subprocess.run([sys.executable,'-u',str(HERE/script),'--gpu',str(a.gpu),'--max-hours',str(a.max_hours),*map(str,opts)],
                                       stdout=log,stderr=subprocess.STDOUT,check=True,timeout=min(h*3600,b.deadline-start-20))
                finally:
                    elapsed=time.time()-start;stop.set();sampler.join()
                s=summary(job);c=s['config'];assert s['steps']==16 and c['gpu']==a.gpu and c['snapshot_device']=='cuda'
                if identity is None:identity=c['identity']
                assert c['identity']==identity
                if job=='time_pure_ce':assert c['mode']=='ce' and not c['cache_gold'] and not c['teacher_run'] and c['reference_forward']=='none'
                print(json.dumps(dict(job=job,card=card,seconds=elapsed,samples=samples)),file=f,flush=True)

if __name__=='__main__':main()
