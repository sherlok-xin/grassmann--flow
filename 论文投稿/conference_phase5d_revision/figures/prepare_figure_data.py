from pathlib import Path
import csv,json,hashlib
import statistics
P=Path(__file__).parent
S=P.parent/'evidence'
def rows(n):return list(csv.DictReader((S/n).open()))
T=rows('teacher_test.csv');R=rows('paired.csv');ST=rows('students.csv')
def contrast(task,key,seed='mean'):
 rr=[r for r in R if r['task']==task and r['contrast']==key and r['seed']==str(seed)]
 assert len(rr)==1,(task,key,seed)
 return rr[0]
D={'provenance':{'precision':'Plots use the archived CSV numbers, with display-only rounding.','status':'Visual revision of already reported results; no new experiments.','uncertainty':'No invented intervals. Figure 4 shows all three paired student seeds and the archived mean; Figure 3 shows archived weighted mean contributions.','source_sha256':{n:hashlib.sha256((S/n).read_bytes()).hexdigest() for n in ['teacher_test.csv','paired.csv','students.csv']},'head_source':'evidence/head_audit.json, validated by audit.py.'},'head':{'vocabulary_rows':151936,'equal_teacher_rows':94,'end_id':151645,'smaller_equal_id':151644,'native_end_of_text_id':151643,'row_parameters':2049},'teacher_test':{},'original_kd_gain_decomposition_millinats':{},'samsum_paired':{'seeds':[42,123,456]}}
head=next(r for r in json.loads((S/'head_audit.json').read_text()) if r['width']==2048)
assert head['multiplicity']==94 and head['record_id']==151645 and 151644 in head['alias_ids']
assert D['head']['vocabulary_rows']==head['vocab'] and D['head']['row_parameters']==head['width']+1
assert head['native_id']==151643 and 151643 not in head['alias_ids']
for task,title in [('smol','SmolTalk2'),('samsum','SAMSum')]:
 tt=[]
 for v in ['original','bias','row']:
  rr=[r for r in T if r['task']==task and r['variant']==v];assert len(rr)==1;tt.append(rr[0])
 ce=[r for r in ST if r['task']==task and r['method']=='ce'];assert len(ce)==3
 D['teacher_test'][title]={'nll':[float(r['total']) for r in tt],'ce_nll':statistics.mean(float(r['nll']) for r in ce),'rouge_l':[float(r['rougeL']) for r in tt],'length':[float(r['length']) for r in tt],'cap':[round(float(r['truncated'])*int(r['generated'])) for r in tt],'n_generation':128}
 r=contrast(task,'original_ce_minus_kd')
 D['original_kd_gain_decomposition_millinats'][title]={'nonfinal':float(r['nonfinal_part'])*1000,'end':float(r['marker_part'])*1000,'full':float(r['gain'])*1000}
 # Numeric components may differ by tiny rescoring precision; check at 1e-7 nats.
 assert abs(float(r['nonfinal_part'])+float(r['marker_part'])-float(r['gain']))<1e-7
for key in ['ce_minus_kd','gate_minus_current']:
 d={}
 for v in ['original','row']:
  d[v]=[float(contrast('samsum',v+'_'+key,s)['gain']) for s in [42,123,456]]
 d['reported_means']=[float(contrast('samsum',v+'_'+key)['gain']) for v in ['original','row']]
 for v,m in zip(['original','row'],d['reported_means']):assert abs(statistics.mean(d[v])-m)<1e-12
 D['samsum_paired'][key]=d
(P/'figure_data.json').write_text(json.dumps(D,indent=2)+'\n')
print('Figure data prepared from three archived CSV files.')
