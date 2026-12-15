"""Resource and numerical probes, training documents only."""
import sys
from budget import launch

gpu=int(sys.argv[1]);mode=sys.argv[2];job='probe_'+mode+(sys.argv[3] if len(sys.argv)>3 else '')
args=['--name',job,'--mode',mode,'--role','continuation','--s0-run','qwen_s42_S0',
      '--teacher-run','qwen_teacher_s42','--lr','5e-6','--snapshot-device','cuda',
      '--targets',1000000,'--smoke-steps',16 if mode=='gate' else 3]
if mode in ('decomposed','current'):args+=['--sample-update','--deterministic-audit']
print(job,launch(gpu,job,'train_modern.py',args,.18))
