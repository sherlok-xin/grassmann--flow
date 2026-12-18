"""Generate auditable paper inputs. In-progress reports cannot become final by default."""
from evidence import (Evidence, EXP, OUT, B, A, TABLES, PAPER, SEEDS, SAM_TEACHER, ROOT,
                      load, csvrows, MEAN, SD, ledger, optimization, times, diagnostic_table, sha, read)
import argparse, json, math

LABEL={'ce':'CE','kd':'KD','A':'Independent','current':'Current','atkd':'ATKD','dkd':'DKD',
       'aekt':'AEKT-NS','gate':'Gate','keep_mass':'Keep-mass','start':'Start','teacher':'Teacher'}
TASK={'smol':'Smol','samsum':'SAMSum'}
def tex(name,text):
    assert 'nan' not in text.lower().split() and 'None' not in text
    (TABLES/f'{name}.tex').write_text(text.strip()+'\n')
def tab(name,fmt,header,rows):
    def row(r):return ' & '.join(map(str,r))+r' \\'
    assert all(len(r)==len(header) for r in rows if r)
    tex(name,'\n'.join([r'\begin{tabular}{@{}'+fmt+r'@{}}\toprule',row(header),r'\midrule',
        *[row(r) if r else r'\midrule' for r in rows],r'\bottomrule\end{tabular}']))
def score(x):return f'{float(x):.5f}'
def overlap(e):
    def counts(t,ref):
        row=e.breadth[t,ref]
        return tuple(f"{row[k]:,}" for k in ['all_nll_win','nll_docs','common_nll_win','gen_docs',
            'nll_win_rouge_win','nll_win_rouge_tie','nll_win_rouge_loss'])
    w,n,a,b,i,j,k=counts('smol','atkd')
    text=(f'Current has lower NLL than ATKD on {w} of {n} Smol documents. Among the {b} documents '
          f'also used for generation, {a} have lower NLL. On these {a}, ROUGE-L is higher on {i}, '
          f'equal on {j} and lower on {k}. These are paired counts after averaging each document '
          'over seeds. A tie in overlap does not imply identical text.')
    if ('samsum','gate') in e.breadth:
        text+=' For Current versus Gate, the corresponding counts (lower NLL on the generation subset; higher, equal, lower overlap within that group) are '
        parts=[]
        for t in TASK:
            _,_,a,b,i,j,k=counts(t,'gate')
            parts.append(f'{a}/{b}; {i}, {j}, {k} on '+TASK[t])
        text+=' and '.join(parts)+'.'
    tex('overlap',text)
def diff(x):return f'${float(x):+.5f}$'
def ci(a):return f"$[{a['lower_doc_ci']:+.4f},{a['upper_doc_ci']:+.4f}]$"

def legacy(e):
    filters=load(EXP/'samsum_data.json')['filters']
    tab('filter','lrrrrrr',['Split','Original','Empty','Duplicate','Too long','Too short','Kept'],
        [[part.title(),*[f'{x.get(k,0):,}' for k in ('raw','empty','normalized_duplicate','over512','short','kept')]]
         for part,x in filters.items()])
    controls={a['run']:a for a in csvrows(A/'mechanism_controls_dev.csv')}
    ts={a['method']:a for a in csvrows(A/'results_multiseed_dev.csv') if a['domain']=='ts'}
    rows=[]
    for t,suffix,label in [('wt2','full_kd','Tuned KD'),('wt2','full_reference','Independent'),
        ('wt2','ablation_fixed','Fixed start'),('wt2','ablation_mean','Batch mean'),
        ('wt2','fixed_effective_lambda','Fixed coefficient'),('wt2','fixed_effective_lambda_scaled','Fixed + scale'),
        ('wt2','cost_control_kd','Longer KD'),('qwen','full_reference','Independent'),
        ('qwen','ablation_mean','Batch mean'),('qwen','ablation_permuted','Permute alternatives')]:
        r=controls[f'{t}_s42_{suffix}'];h=float(r['allocation_gpu_hours'])
        if suffix=='full_reference':h+=float(controls[f'{t}_s42_full_ce']['allocation_gpu_hours'])
        rows.append(['WT2' if t=='wt2' else 'Smol',label,score(r['selected_dev_nll']),score(r['final_dev_nll']),
            f'{h:.3f}' if t=='wt2' and suffix in ('full_reference','cost_control_kd') else '--'])
    for m,r in ts.items():rows.append(['TinyStories',LABEL['A' if m=='reference' else m],score(r['selected_dev_nll']),score(r['final_dev_nll']),'--'])
    tab('legacy','llrrr',['Task','Intervention','Selected','Last','GPU h'],rows)
    f={r['H']:r for r in csvrows(A/'fork_horizon_summary.csv') if r['action']=='reference'}
    tex('forks', 'After '+', '.join(f)+' steps, mean control NLL (CE minus Independent) is '
        +', '.join(diff(x['mean_A_H_across_states'])+' ('+x['positive_states']+'/'+x['states']+' positive)'
                   for x in f.values())+', respectively.')
    controls=[]
    for m,l in [('ce','CE'),('weighted_ce','Weighted CE'),('kd','KD'),('current','Current'),('kd_adapted','KD + extra teacher tuning'),('current_adapted','Current + extra teacher tuning')]:
        r=e.rows['smol',m,42];controls.append([l,score(r['dev_nll']),score(r['test_nll']),score(r['rougeL'])])
    tab('controls','lrrr',['Arm','Dev NLL','Test NLL','R-L'],controls)
    audit=csvrows(EXP/'qwen_numerical_check.csv')
    tab('checks','rrrrr',['Step',r'$|\Delta L|$',r'$\|g_q\|_2$',r'$\|g_{\rm split}\|_2$','Update cosine'],
        [[a['step'],f"{float(a['abs_loss_gap']):.2e}",score(a['projected_grad']),score(a['split_grad']),score(a['sample_cosine'])] for a in audit])

def primary(e):
    effects=[];chosen=[];opt=[];samples=[]
    for t in e.ids:
        rows=[]
        for m in e.methods(t):
            nll=e.array(t,m,'test_nll');rl=e.array(t,m,'rougeL');h=e.array(t,m,'training_h')
            ds=e.array(t,'ce','test_nll')-nll
            rows.append([LABEL[m],score(nll.mean()),score(rl.mean()),*[diff(d) if m!='ce' else '--' for d in ds],
                         diff(ds.mean()) if m!='ce' else '--',score(ds.std(ddof=1)) if m!='ce' else '--',f'{h.mean():.2f}'])
            if m!='current':
                r=e.pair(t,'current',m)[-1]
                effects.append([TASK[t],LABEL[m],diff(r['nll_gain']),score(r['sample_sd']),
                    str(r['better_nll'])+'/3',diff(r['delta_rouge']),ci(r)])
            if t=='samsum':
                samples.append([LABEL[m],score(e.array(t,m,'dev_nll').mean()),
                    *[int(v) for v in e.array(t,m,'selected_step')],
                    *[f'{e.array(t,m,k).mean()*scale:.2f}' for k,scale in [('length',1),('empty',100),('truncated',100)]]])
            opt.append([TASK[t],LABEL[m],*[f'{e.array(t,m,k).mean():.4f}' for k in ('clip_fraction','preclip_norm_mean','update_norm_mean')]])
        tab(t,'lrrrrrrrr',['Method','NLL','R-L','42','123','456','Gain','SD','h'],rows)
    tab('effects','llrrrrr',['Task','Reference','Gain','SD','Wins',r'$\Delta$R-L','Document interval'],effects)
    tab('optimization','llrrr',['Task','Arm','Clipped',r'$\|g\|_2$',r'$\|\Delta\theta\|_2$'],opt)
    if samples:tab('generation','lrrrrrrr',['Arm','Dev','42','123','456','Length',r'Empty (\%)',r'Cap (\%)'],samples)

def screen(final):
    rows=[]
    old=load(B/'literature_selection.json')['screens']
    for i,n in [(0,'ATKD'),(2,'ToDi')]:
        rows.append(['Smol (prior)',n,'250k',*[score(x['final_dev_nll']) for x in old[i:i+2]],'--'])
    if final:
        for t in TASK:
            d=load(EXP/f'{t}_confirmation.json')
            for m in ('dkd','aekt'):
                scores=[d['scores'][f'{t}_short_{m}_{k}'] for k in (25,100)]
                rows.append([TASK[t],LABEL[m],f"{d['short_targets']//1000}k",*map(score,scores),
                    score(d['full42_dev']) if d['mode']==m else '--'])
    tab('screen','llrrrr',['Task','Method','Targets',r'$\lambda=.25$',r'$\lambda=1$','Full selected'],rows)

def timing_table(cost):
    rows=[]
    names={'pure_ce':'Pure CE','producer':'Reference production','consumer':'Reference use','A1':'Independent (one use)','A3':'Independent (three uses)'}
    for key,x in cost.items():
        desc=names.get(key,LABEL.get(key,key.replace('_',' / ').upper()))
        if key.startswith(('dkd_','aekt_')):
            m,w=key.split('_');desc=LABEL[m]+' '+str(float(w)/100)
        rows.append([desc,f"{x['step']:.3f}",f"{x['sd']:.3f}" if x['sd']!='' else '--',
            f"{x['tps']:.1f}",f"{x['peak']:.2f}",f"{x['relative_to_ce']:.2f}"])
    tab('timing','lrrrrr',['Training path','s/step','SD','Targets/s','GiB','vs. CE'],rows)

def macros(e,final,cost,diagnostic):
    def pair(t,ref):return e.pair(t,'current',ref)[-1]
    def gain(t,ref):return f"{pair(t,ref)['nll_gain']:.6f}"
    sam=load(EXP/'samsum_protocol.json');a=e.rows['smol','ce',42]
    nums={'SmolCE':gain('smol','ce'),'SmolAT':gain('smol','atkd'),
        'GapA':f"{-pair('smol','A')['nll_gain']:.6f}",
        'SmolTeacher':score(e.rows['smol','current',42]['teacher_dev_nll']),
        'SmolStart':score(a['s0_dev_nll']),'SmolCEDev':score(a['dev_nll']),
        'SmolPlus':score(load(B/'teacher_extension.json')['selected_dev_nll']),
        'PilotStart':score(sam['ce_pilot_initial']),'PilotFinish':score(sam['ce_pilot_selected']),
        'PilotRate':f"{sam['pilot_rate']:.1f}", 'HumanBudget':f"{sam['targets']:,}",
        'Vocabulary':f"{load(OUT/'modern_runs/probe_current/config.json')['vocabulary']:,}",
        'SerWeights':f"{load(OUT/'modern_runs/probe_current/config.json')['vocabulary']**2:,}",
        'PPLChange':f"{100*(1-math.exp(-float(gain('smol','ce')))):.2f}",
        'WTCoef':f"{load(A/'wt2_coefficient_controls.json')['fixed_lambda']:.4f}",
        'WTScale':f"{load(A/'wt2_coefficient_controls.json')['matched_constant_CE_coefficient']:.4f}"}
    if final:
        for t,prefix in [('smol','Smol'),('samsum','Human')]:
            scr=load(EXP/f'{t}_screen.json');mode=scr['mode']
            nums[prefix+'Neighbor']=LABEL[mode];nums[prefix+'Lambda']=str(scr['lam'])
            for m,word in [('gate','Gate'),(mode,'Near'),('ce','CE'),('kd','KD')]:
                r=pair(t,m);nums[prefix+word+'Diff']=diff(r['nll_gain']);nums[prefix+word+'Win']=str(r['better_nll'])
            nums[prefix+'Clip']=f"{100*min(e.array(t,m,'clip_fraction').min() for m in e.methods(t)):.1f}"
        nums.update(HumanTeacher=score(e.rows['samsum','teacher',42]['dev_nll']),
            HumanStart=score(e.array('samsum','start','dev_nll').mean()),HumanCE=score(e.array('samsum','ce','dev_nll').mean()),
            HumanTeacherTest=score(e.rows['samsum','teacher',42]['test_nll']),HumanStartTest=score(e.array('samsum','start','test_nll').mean()),
            CostCE=f"{cost['current']['relative_to_ce']:.2f}",CostKD=f"{cost['current']['step']/cost['kd']['step']:.2f}",
            CostGate=f"{cost['current']['step']/cost['gate']['step']:.2f}",
            CostA=f"{cost['current']['step']/cost['A1']['step']:.2f}",CostReuse=f"{cost['current']['step']/cost['A3']['step']:.2f}")
    tex('numbers','\n'.join([r'\newif\ifcomplete',r'\completetrue' if final else r'\completefalse',
        r'\newif\ifdiagnostic',r'\diagnostictrue' if diagnostic else r'\diagnosticfalse']+
        ['\\newcommand{\\'+k+'}{'+v+'}' for k,v in nums.items()]))

def interpretation(e,cost,diagnostic):
    by_task={}
    for t in TASK:
        gate=e.pair(t,'current','gate')[-1];k=gate['better_nll']
        by_task[t]=k
    assert by_task=={'smol':3,'samsum':0}
    verdict=('Retaining alternatives improved test likelihood on Smol but reduced it on SAMSum, '
             'with the same direction in all three pairs within each task.')
    tex('abstract_end',r'''Both strategies reduce test negative log-likelihood relative to cross-entropy on both tasks. Yet the additional gain from retaining alternatives is \SmolGateDiff{} nats per token on SmolTalk2 and \HumanGateDiff{} on SAMSum. All three pairs agree within each task. Greedy ROUGE-L favors retention on SmolTalk2, while the paired document interval includes zero on SAMSum. An improvement over cross-entropy alone therefore does not show that the teacher distribution over alternatives is useful.''')
    d=load(EXP/'promotion.json');keep=e.rows['smol','keep_mass',42]
    extra='The keep-mass rule changes selected development NLL relative to Current by '+diff(-d['smold42_current_minus_keep'])+f" on Smol seed 42. Its test NLL is {score(keep['test_nll'])}. "
    if d['promote']:
        extra+='It met the expansion criterion. Its paired gains over Current are '+ ' and '.join(diff(e.pair(t,'keep_mass','current')[-1]['nll_gain']) for t in TASK)+' on Smol and SAMSum, respectively. This is a development-selected extension.'
    else:
        extra+=('It missed the development margin.' if d['smold42_current_minus_keep']<.001 else 'The expansion did not fit the reserved budget.')+' This is a single-seed observation.'
    tex('contrast',r'''On Smol, Current lowers NLL relative to Gate in \SmolGateWin{} of three pairs (mean gain \SmolGateDiff{}). Table~\ref{tab:screen} identifies \SmolNeighbor{} at $\lambda=\SmolLambda{}$ as the new comparator. Against it, Current gains \SmolNearDiff{} nats on average (\SmolNearWin{}/3 positive). The first comparison changes only the retained conditional term at a common forward pass. The second also changes the weighting of the binary term.

'''+extra)
    def gen(t):
        a=e.pair(t,'current','gate')[-1]
        return ('overlaps zero' if a['lower_doc_ci']<=0<=a['upper_doc_ci'] else ('lies above zero' if a['lower_doc_ci']>0 else 'lies below zero'))
    tex('human',r'''Against CE and ordinary KD on SAMSum, Current has mean NLL gains of \HumanCEDiff{} and \HumanKDDiff{}. Its gain over Gate is \HumanGateDiff{} (\HumanGateWin{}/3 positive). The selected comparator is \HumanNeighbor{} with $\lambda=\HumanLambda{}$; the corresponding gain is \HumanNearDiff{} (\HumanNearWin{}/3 positive). '''+
        'The paired document interval for the ROUGE-L difference between Current and Gate '+gen('samsum')+' on SAMSum and '+gen('smol')+' on Smol. These comparisons concern overlap with one reference, not a human preference judgment.')
    tex('conclusion',verdict+' A whole-token gate already improved on CE in both settings at essentially the same training cost as Current. For a new summarization task, compare these two rules on paired development examples before retaining the extra term. If the aim is better summaries, evaluate the resulting generations directly: likelihood alone did not resolve that choice.')
    if diagnostic:
        diagnostic_inputs(diagnostic)
    return verdict

def diagnostic_inputs(diagnostic):
    if diagnostic:
        tab('diagnostic','llrrrrrr',['Task','State','Off','Gap','Mass','Extra L1','Keep L1',r'$f^\prime<0$'],
            [[TASK[x['task']],LABEL[x['method']],*[f'{x[k]:.3f}' for k in ('off','gap','weight','l1','keep_l1','negative_given_active')]] for x in diagnostic])
        a,b=[v for v in diagnostic if v['method']=='current']
        tex('slope',r'At the Current checkpoints the isolated slope in Eq.~\ref{eq:slope} was negative on '
            +f"{a['negative_count']:,}/{a['active_count']:,} active Smol tokens and "
            +f"{b['negative_count']:,}/{b['active_count']:,} active SAMSum tokens. "
            +'This post hoc statistic concerns gold prefixes, not the effect of an AdamW step.')

def matched(e,folder,primary_only):
    from evidence import trajectory
    rows=trajectory(e,folder)
    def delta(t,stage):
        values=[r['dev_gain'] for r in rows if r['task']==t and r['stage']==stage]
        assert len(values)==3 and all(v*(1 if t=='smol' else -1)>0 for v in values)
        return diff(MEAN(values))
    tex('midpoint','The reversal was already visible halfway through training. Mean Gate minus Current development NLL was '
        +delta('smol','half')+' on Smol and '+delta('samsum','half')+' on SAMSum. At the end these differences were '
        +delta('smol','last')+' and '+delta('samsum','last')+
        ', respectively. The signs held in all six pairs at both checkpoints. Both rules selected the terminal checkpoint in every pair, so different stopping times cannot account for the reversal.')
    a,b=[e.pair(t,'current','gate')[-1] for t in TASK]
    assert all(all(r['nll_gain']*r['dev_gain']>0 for r in e.pair(t,'current','gate')[:3]) for t in TASK)
    assert all(e.pair(t,m,'ce')[-1]['better_nll']==3 for t in TASK for m in ('current','gate'))
    assert all(e.pair(t,'kd','ce')[-1]['better_nll']==0 for t in TASK)
    def pct(r):return f"{abs(r['relative_ppl_pct']):.2f}"+r'\%'
    def band(r):return f"$[{r['nll_doc_lo']:+.5f},{r['nll_doc_hi']:+.5f}]$"
    tex('matched',r'''The three paired development differences agree in sign with the test differences on each task. Relative to Gate, the geometric mean perplexity of Current is '''
        +pct(a)+' lower on Smol and '+pct(b)+' higher on SAMSum. The paired document intervals for the NLL gain are '
        +band(a)+' and '+band(b)+', respectively. Neither interval captures variation across teachers.')
    names={r['run'] for (t,m,s),r in e.rows.items() if r['origin']=='5C' and m not in ('teacher','start')}
    records=[r for r in csvrows(folder/'optimization.csv') if r['name'] in names]
    assert len(names)==len(records)==22
    assert all(float(r['clip'])==1 and float(r['nonfinite'])==0 for r in records)
    n=sum(int(r['steps']) for r in records)
    tex('clip',f'All {n:,} updates in the {len(records)} new full continuations triggered clipping. All remained finite.')
    if primary_only:
        tex('stop','We use only teacher-forced logits for KD. The SAMSum teacher completed all likelihood evaluations, but its greedy run timed out after 376 of 801 summaries, all at the length cap. We exclude that partial overlap score. Every student generation set is complete.')
    else:
        supplement(e,folder)

def supplement(e,folder):
    from evidence import teacher_pair
    pair=teacher_pair(e,folder)
    render_supplement(e,folder,pair)

def render_supplement(e,folder,pair):
    s=e.rows['samsum','teacher',42]
    assert s['gen_docs']==801
    stops=csvrows(folder/'stop_probe.csv')
    ends=csvrows(folder/'end_token_dev.csv')
    cached,plain=[sum(r['ended']=='True' for r in stops if r['cache']==k) for k in ['True','False']]
    def end(m,k):
        return float(next(r[k] for r in ends if r['task']=='samsum' and r['method']==m))
    def contrast(t,k):
        scores={r['method']:float(r[k]) for r in ends if r['task']==t}
        assert (scores['teacher']<scores['ce'])==(k=='content_nll')
        return f"{scores['teacher']:.3f} vs. {scores['ce']:.3f}"
    tex('stop',r'''\paragraph{Teacher decoding.}
The SAMSum teacher reached the length cap without a stop marker on '''
        +str(round(s['truncated']*801))+r''' of 801 test cases (ROUGE-L '''+score(s['rougeL'])+'). '
        +f'The first attempt timed out after 376 cases. We preserved that prefix and decoded the rest without changing the rule. '
        +f'On four development prompts, {cached} cached and {plain} uncached generations stopped. '
        +'With gold prefixes on 256 development documents, the end marker was the top prediction on '
        +f"{100*end('teacher','top1'):.1f}"+r'\% for the teacher and '+f"{100*end('ce','top1'):.1f}"
        +r'\% for CE (seed 42). KD uses reference prefixes, never teacher generations. '
        +r'On the first 256 development examples per task, excluding just the final marker reverses the teacher--CE ranking. '
        +f"Teacher vs. CE non-final NLL is {contrast('smol','content_nll')} on Smol and "
        +f"{contrast('samsum','content_nll')} on SAMSum. The corresponding losses on the final marker are "
        +f"{contrast('smol','end_nll')} and {contrast('samsum','end_nll')}. "
        +'The full response score therefore obscures where the teacher is informative.')
    q=pair[2];x=q['gate_minus_current_nll']
    tex('second',r'''\paragraph{Second teacher.}
After inspecting the main tests, we repeated only the Smol comparison at student seed 42 with an independently adapted teacher (seed 123). We kept both training plans fixed and locked both checkpoints by development NLL before scoring. Teacher development NLL was '''
        +score(q['teacher_dev_nll'])+'. Gate minus Current test NLL changed from '+diff(pair[0]['gate_minus_current_nll'])
        +' to '+diff(x)+', with a Current minus Gate ROUGE-L difference of '+diff(q['current_minus_gate_rouge'])+'. '
        +('The NLL ordering persisted' if x>0 else 'The original NLL advantage did not persist')
        +' for this student. This is one additional teacher pair, not a fourth student preparation.')

def report(e,folder,final,cost,train,total,diag):
    lines=['# 选择性教师监督｜'+('三种子主比较与补充审计' if diag else '锁定的三种子主比较'),'','最重要的发现是配对排序反转：两种选择性方法相对 CE 都有小幅改善；但只在 Smol 上，保留备选词比直接跳过更好。SAMSum 的三个种子则全部相反。没有依据用“普遍优于简易方法”或“解决了摘要质量问题”作卖点。','',
        '正值有利于 Current。NLL 差为参照减 Current，ROUGE-L 差方向相反。SD 是三个学生起点的配对样本标准差；区间只对固定模型的文档重采样，不能替代多种子。','',
        '|任务|参照|NLL 差 ± SD|正向|ROUGE-L 差 [文档 95% 区间]|正向|','|---|---|---:|---:|---:|---:|']
    for v in e.paired:
        if v['seed']=='mean' and v['method']=='current':
            lines.append(f"|{TASK[v['task']]}|{LABEL[v['reference']]}|{v['nll_gain']:+.6f} ± {v['sample_sd']:.6f}|{v['better_nll']}/3|{v['delta_rouge']:+.6f} [{v['lower_doc_ci']:+.6f}, {v['upper_doc_ci']:+.6f}]|{v['better_rouge']}/3|")
    lines+=['','Smol 原测试集已曝光。相对 ATKD 的似然差不能推广为稳定生成优势；独立参考仍有更低 NLL。Qwen A 的均值权重与置换，以及 WT2、TinyStories 是不同协议的探索性开发集结果，不并入主表。']
    lines+=['','逐文档核验（描述性）：每篇先在三个配对种子上平均，再按同一文档对齐指标。分数持平不是文本相同。完整交叉计数见 `document_crosswalk.csv`。']
    for (t,m),r in e.breadth.items():
        if m not in ('atkd','gate','dkd','aekt'):continue
        lines+=['',f"{TASK[t]} 对 {LABEL[m]}：全部文档中 {r['all_nll_win']}/{r['nll_docs']} 篇 NLL 更低。在也做生成的 {r['gen_docs']} 篇中，{r['common_nll_win']} 篇 NLL 更低，其中 ROUGE-L 升 / 平 / 降分别为 {r['nll_win_rouge_win']} / {r['nll_win_rouge_tie']} / {r['nll_win_rouge_loss']}。"]
    if final:
        thermal=csvrows(folder/'timing_health.csv')
        warm=sum(r.get('sw_thermal')=='Active' for r in thermal)
        hot=sum(r.get('hw_thermal')=='Active' for r in thermal)
        valid=sum(bool(r.get('temp_C')) for r in thermal)
        lines+=['',f'同卡计时期间（含初始化）约每 2 秒读取硬件状态：{valid}/{len(thermal)} 次有效，软件限温 {warm} 次，硬件限温 {hot} 次。保留所有时段；连续短测不能消除热状态、运行顺序和共享主机波动。']
        for t in TASK:
            scr=load(EXP/f'{t}_confirmation.json');g=e.pair(t,'current','gate')[-1]
            n=e.pair(t,'current',scr['mode'])[-1];ce=e.pair(t,'current','ce')[-1]
            result=('三对都优于' if g['better_nll']==3 else '三对都差于' if g['better_nll']==0 else '没有稳定优于')
            lines+=['',f"{TASK[t]}：Current 在 NLL 上{result}简单 gate，折算相对 gate 的几何平均困惑度降幅 {100*(1-math.exp(-g['nll_gain'])):+.3f}%。相对 CE 为 {ce['nll_gain']:+.6f} nats；任务内短筛选择 {LABEL[scr['mode']]} λ={scr['lam']}，相对该近邻 {n['nll_gain']:+.6f} nats。短筛只比较指定配置，不能代表方法最优表现。"]
        lines+=['',f"SAMSum 教师、S0 与 CE 的开发集 NLL：{score(e.rows['samsum','teacher',42]['dev_nll'])} / {score(e.array('samsum','start','dev_nll').mean())} / {score(e.array('samsum','ce','dev_nll').mean())}。教师有不同的数据暴露，不能把跨任务差异解释成人工参考的因果效应。",
                '',f"同卡 Current 单步成本为纯 CE 的 {cost['current']['relative_to_ce']:.3f} 倍、普通 KD 的 {cost['current']['step']/cost['kd']['step']:.3f} 倍、独立参考一次使用的 {cost['current']['step']/cost['A1']['step']:.3f} 倍。没有部署提速。训练类别 {train:.4f} GPUh，全部新增 {total:.4f}/60 GPUh，包含失败。",
                '', '开发集机制诊断见 diagnostics.csv。' if diag else '可选开发集机制诊断未完成，不推断触发比例。']
    else:
        lines+=['','新任务尚未完成；不报告新测试结果。SAMSum 的开发预算见 samsum_protocol.json。']
    lines+=['','`CLIP_SATURATION_WARNING`：按更新比例记录，不等于非有限或失败。不要将重度裁剪结果解释为优化中性。逐种子数值见 results_multiseed.csv；配对差和文档区间见 paired_effects.csv；证据哈希、选点和实际计费见 evidence_index.csv、optimization.csv、budget.csv。']
    mid=csvrows(folder/'matched_dev.csv')
    lines+=['','## 论文判断与复核入口','']
    for t in TASK:
        v=[float(r['dev_gain']) for r in mid if r['task']==t and r['stage']=='half']
        lines.append(f"{TASK[t]}：训练过半时，开发集 Gate − Current 为 {MEAN(v):+.6f}；两组均选末次检查点。")
    lines+=['','上述方向在同任务三个学生起点的半程、终点和测试集上一致，不能用不同早停步数解释。见 matched_dev.csv。'
            '两位任务教师的 dev NLL 均高于各自学生起点，实验不能回答强教师是否也如此。'
            'DKD 对照的两套 ROUGE-L 差值区间均跨零。','',
            '局部结论：相同的正确词 logit 导数不保证正确词概率受到保护。正文式 (5) 和 logit_check.json 是直接 logit 步的反例与数值校验，不是 AdamW 最终效应。']
    if diag:
        extra=csvrows(folder/'teacher_pair.csv')[2]
        teacher=e.rows['samsum','teacher',42]
        lines+=['','## 主测试曝光后的独立补充','',
            f"固定 Smol 学生 42，改用教师 123：Gate − Current NLL {float(extra['gate_minus_current_nll']):+.6f}，Current − Gate ROUGE-L {float(extra['current_minus_gate_rouge']):+.6f}。不计为第四个学生种子。见 teacher_pair.csv。",'',
            f"SAMSum 教师补齐 801 篇：ROUGE-L {teacher['rougeL']:.6f}，长度上限触发 {round(teacher['truncated']*801)}/801。保留最初超时记录。开发集结束标记与缓存核查见 end_token_dev.csv、stop_probe.csv。"]
    else:
        lines+=['','本版预算截至原 66 笔回执，不包含 FOLLOWUP.md 中单列的追加工作。25 个新学生端点、18 个复用端点均完成。'
                'SAMSum 教师 801 篇 NLL 已核验，生成因超时只保存前 376 篇，本版不报告其生成均值。不使用教师生成文本训练学生。']
    (folder/'SUMMARY_ZH.md').write_text('\n'.join(lines)+'\n')

def main():
    p=argparse.ArgumentParser();m=p.add_mutually_exclusive_group()
    m.add_argument('--primary',action='store_true');m.add_argument('--interim',action='store_true');args=p.parse_args()
    final=not args.interim
    if not final and (EXP/'modern_test_lock.json').exists():raise SystemExit('Do not overwrite a locked manuscript with interim output')
    folder=EXP/'results' if final else EXP/'interim'
    e=Evidence();e.legacy();cost={};diag=[]
    if final:
        if not args.primary:
            assert all(r['status']!='running' for r in read().values()),'ledger still active'
        elif (folder/'teacher_pair.csv').exists():raise RuntimeError('Do not replace completed supplement')
        e.fresh(args.primary)
    e.compare();e.publish(folder);overlap(e)
    train,total=ledger(folder,args.primary);optimization(folder,args.primary)
    from logit_check import verify_slopes
    (folder/'logit_check.json').write_text(json.dumps(verify_slopes(),indent=2)+'\n')
    from paired_plot import plot
    plot(folder)
    if final:
        cost=times(folder);diag=[] if args.primary else diagnostic_table(folder);timing_table(cost);interpretation(e,cost,diag)
    matched(e,folder,args.primary)
    legacy(e);primary(e);screen(final);macros(e,final,cost,diag)
    report(e,folder,final,cost,train,total,diag)
    print(folder,len(e.rows),'endpoints')

if __name__=='__main__':main()
