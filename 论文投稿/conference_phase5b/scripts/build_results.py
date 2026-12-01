"""CPU-only manuscript tables/figures from frozen CSVs. No model evaluation."""
from pathlib import Path
import csv,json,hashlib,statistics as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
P=Path(__file__).resolve().parents[1]
def read(n):return list(csv.DictReader((P/'data'/n).open()))
r=read('results_multiseed.csv');by={(x['method'],int(x['seed'])):x for x in r};methods=['ce','kd','A','current','literature'];names={'ce':'CE','kd':'KD','A':'Independent reference A','current':'Current','literature':'ATKD','weighted_ce':'Weighted CE'}
for x in r:
 c=by[('ce',int(x['seed']))]
 for metric,gain,sign in [('test_nll','test_gain_vs_ce',-1),('dev_nll','dev_gain_vs_ce',-1),('rougeL','rougeL_gain_vs_ce',1)]:
  assert abs(float(x[gain])-sign*(float(x[metric])-float(c[metric])))<1e-12
for x in read('paired_current_comparisons.csv'):
 seed=int(x['seed']); cur=by[('current',seed)]; other=by[(x['comparator'],seed)]
 for metric,key,sign in [('test_nll','test_nll_gain',-1),('dev_nll','dev_nll_gain',-1),('rougeL','rougeL_gain',1)]:
  assert abs(float(x[key])-sign*(float(cur[metric])-float(other[metric])))<1e-12
for x in read('paired_document_bootstrap.csv'):
 seed=int(x['seed'])
 assert int(x['documents'])==512
 assert abs(float(x['effect'])-(float(by[('current',seed)]['rougeL'])-float(by[(x['comparator'],seed)]['rougeL'])))<1e-12
 assert float(x['low'])<=float(x['high'])
src=json.loads((P/'metadata/data_sources.json').read_text())
for f,h in src['sha256'].items():assert hashlib.sha256((P/'data'/f).read_bytes()).hexdigest()==h
stats=[]
for m in methods:
 rr=[x for x in r if x['method']==m];d={'method':m}
 for k in ['test_nll','test_gain_vs_ce','rougeL','rougeL_gain_vs_ce','original_training_gpu_hours','one_use_training_gpu_hours_including_reference']:
  v=[float(x[k]) for x in rr];d[k+'_mean']=st.mean(v);d[k+'_sd']=st.stdev(v)
 stats.append(d)
for x in read('results_stats.csv'):
 if x['method'] in methods:
  vals=[float(z[x['metric']]) for z in r if z['method']==x['method']]
  assert abs(st.mean(vals)-float(x['mean']))<1e-12
  assert abs(st.stdev(vals)-float(x['sample_sd']))<1e-12
fmt=lambda m,s: f'{m:.6f} $\\pm$ {s:.6f}'
def table(name,head,rows,cols):
 text='\\begin{tabular}{'+cols+'}\n\\toprule\n'+head+' \\\\\n\\midrule\n'+'\n'.join(' & '.join(row)+' \\\\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n';(P/'tables'/name).write_text(text)
for name,record in json.loads((P/'metadata/settings_sources.json').read_text()).items():
 assert hashlib.sha256((P/'metadata'/name).read_bytes()).hexdigest()==record['sha256']
data=json.loads((P/'metadata/modern_data.json').read_text())['files']
table('data.tex','Partition & Examples & Available targets',[[label,f"{data[key]['examples']:,}",f"{data[key]['unique_response_targets']:,}"] for key,label in [('preparation','Preparation'),('continuation','Continuation train'),('control','Unused control'),('dev','Development'),('test','Test')]],'lrr')
screens=json.loads((P/'metadata/literature_selection.json').read_text())['screens']
table('screens.tex','Method & $\\lambda$ & Dev NLL',[[x['name'].split('_')[1].replace('atkd','ATKD').replace('todi','ToDi'),f"{float(x['name'].split('_l')[-1]):g}",f"{x['final_dev_nll']:.6f}"] for x in screens],'lrr')
table('main.tex','Method & Test NLL & Gain over CE & ROUGE-L',[[names[s['method']],fmt(s['test_nll_mean'],s['test_nll_sd']),fmt(s['test_gain_vs_ce_mean'],s['test_gain_vs_ce_sd']),fmt(s['rougeL_mean'],s['rougeL_sd'])] for s in stats],'lrrr')
table('per_seed.tex','Seed & Method & Test NLL & Gain over CE & ROUGE-L',[[str(seed),names[m],f"{float(by[(m,seed)]['test_nll']):.6f}",f"{float(by[(m,seed)]['test_gain_vs_ce']):+.6f}",f"{float(by[(m,seed)]['rougeL']):.6f}"] for seed in [42,123,456] for m in methods],'rlrrr')
control_methods=['ce','kd','A','current','weighted_ce','kd_adapted','current_adapted'];cn=names|{'kd_adapted':'KD, adapted teacher','current_adapted':'Current, adapted teacher'}
table('controls.tex','Seed-42 arm & Test NLL & Gain over CE & ROUGE-L',[[cn[m],f"{float(by[(m,42)]['test_nll']):.6f}",f"{float(by[(m,42)]['test_gain_vs_ce']):+.6f}",f"{float(by[(m,42)]['rougeL']):.6f}"] for m in control_methods],'lrrr')
table('optimization.tex','Seed-42 arm & Preclip norm & Update norm & Clip fraction',[[cn[m],f"{float(by[(m,42)]['preclip_norm_mean']):.3f}",f"{float(by[(m,42)]['update_norm_mean']):.6f}",f"{float(by[(m,42)]['clip_fraction']):.3f}"] for m in ['ce','kd','A','current','weighted_ce','kd_adapted','current_adapted']],'lrrr')
cs={x['name']:x for x in read('cost_same_gpu.csv')};costs=[('CE reference production','cost_gpu_ce16'),('A, student stage','cost_gpu_A16'),('Current','cost_gpu_current16'),('ATKD, probe','smoke_gpu_atkd16'),('Weighted CE','smoke_gpu_weighted_ce16')]
cr=[[n,f"{float(cs[k]['step_seconds']):.3f}",f"{float(cs[k]['peak_memory_GiB']):.2f}"] for n,k in costs];total=float(cs['cost_gpu_ce16']['step_seconds'])+float(cs['cost_gpu_A16']['step_seconds']);cr.append(['A + CE reference',f'{total:.3f}','sequential'])
table('cost_probe.tex','Workflow & Seconds/update & Peak GiB',cr,'lrr')
table('full_cost.tex','Workflow & Observed GPU hours & Snapshot location',[[names[s['method']],f"{s['one_use_training_gpu_hours_including_reference_mean']:.3f} $\\pm$ {s['one_use_training_gpu_hours_including_reference_sd']:.3f}",'CPU' if s['method'] in ['ce','kd','A'] else 'GPU'] for s in stats],'lrl')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'legend.fontsize':7,'pdf.fonttype':42,'svg.fonttype':'none','axes.spines.top':False,'axes.spines.right':False})
colors=['#0072B2','#D55E00','#009E73'];marks=['o','s','^'];pairs=read('paired_current_comparisons.csv')
fig,ax=plt.subplots(figsize=(4.8,2.45),layout='constrained');comp=['ce','kd','A','literature']
for j,seed in enumerate([42,123,456]):
 vals=[float(next(x for x in pairs if int(x['seed'])==seed and x['comparator']==c)['test_nll_gain']) for c in comp]
 ax.scatter(np.arange(4)+(j-1)*.13,np.array(vals)*1000,label=f'Seed {seed}',color=colors[j],marker=marks[j],s=27,zorder=3)
ax.axhline(0,color='.35',lw=.8);ax.set_xticks(range(4),['CE','KD','A','ATKD']);ax.set_xlabel('Comparator');ax.set_ylabel('NLL(comparator) − NLL(current)\n(× 10⁻³ nats / target)');ax.legend(ncol=3,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False);ax.grid(axis='y',alpha=.2)
fig.savefig(P/'figures/test_nll_pairs.pdf');plt.close(fig)
boot=read('paired_document_bootstrap.csv');fig,ax=plt.subplots(figsize=(4.8,2.65),layout='constrained');yy=0;labels=[]
for c in ['ce','literature','A']:
 for j,seed in enumerate([42,123,456]):
  x=next(z for z in boot if z['comparator']==c and int(z['seed'])==seed);v,lo,hi=[float(x[k])*100 for k in ['effect','low','high']]
  ax.errorbar(v,yy,xerr=[[v-lo],[hi-v]],fmt=marks[j],color=colors[j],capsize=2,ms=4,lw=.8);labels.append(f"{names[c]} / {seed}");yy+=1
 yy+=.6
pos=[0,1,2,3.6,4.6,5.6,7.2,8.2,9.2];ax.set_yticks(pos,labels);ax.invert_yaxis();ax.axvline(0,color='.4',lw=.8);ax.set_xlabel('Current − comparator ROUGE-L (percentage points)');ax.grid(axis='x',alpha=.18)
fig.savefig(P/'figures/rouge_uncertainty.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(4.8,2.45),layout='constrained');labels=['CE reference\nproduction','ATKD\nprobe','Current','A + CE\nreference'];times=[float(cs['cost_gpu_ce16']['step_seconds']),float(cs['smoke_gpu_atkd16']['step_seconds']),float(cs['cost_gpu_current16']['step_seconds']),total]
bars=ax.barh(range(4),times,color=['#999999','#56B4E9','#009E73','#E69F00'],height=.57);ax.set_yticks(range(4),labels);ax.invert_yaxis();ax.set_xlabel('Steady-state seconds per update (same GPU)');ax.set_xlim(0,5.5)
for b,v in zip(bars,times):ax.text(v+.06,b.get_y()+b.get_height()/2,f'{v:.3f}',va='center',fontsize=8)
fig.savefig(P/'figures/training_cost.pdf');plt.close(fig)
(P/'metadata/numeric_audit.json').write_text(json.dumps({'status':'PASS','rows':len(r),'source_hashes_verified':True,'all_gain_formulas_verified':True,'all_three_seed_mean_and_sample_sd_verified':True,'aggregate':stats,'cost_current_over_A_plus_reference':times[2]/times[3],'figures':{'test_nll_pairs.pdf':'paired_current_comparisons.csv','rouge_uncertainty.pdf':'paired_document_bootstrap.csv','training_cost.pdf':'cost_same_gpu.csv'}},indent=2)+'\n')
print('PASS: 18 rows, frozen CSV hashes, paired gains, sample SD; 8 tables and 3 vector figures generated.')
