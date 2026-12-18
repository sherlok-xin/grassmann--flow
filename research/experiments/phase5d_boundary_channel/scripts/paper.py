"""Generate all new numbers from verified tables. The prior paper is a read-only dependency."""
from analyze import *
import math

TASK={'smol':'Smol','samsum':'SAMSum'}
NAME={'original':'Original','swap':'Swap','bias':'Bias','row':'Row','kd':'KD','gate':'Gate','current':'Current','ce':'CE'}

def tex(name,body):
    path=PAPER/'tables'/f'{name}.tex'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(body.strip()+'\n')

def tab(label,caption,cols,rows):
    def tr(row):return ' & '.join(map(str,row))+r' \\'
    return '\n'.join([r'\begin{table}[htbp]\centering\small',r'\caption{'+caption+r'}\label{tab:'+label+'}',
        r'\begin{tabular}{@{}'+cols+r'@{}}\toprule',tr(rows[0]),r'\midrule',
        *[tr(r) if r else r'\midrule' for r in rows[1:]],r'\bottomrule\end{tabular}',r'\end{table}'])

def number(n):return f'{float(n):.4f}'
def diff(x):return f'${float(x):+.5f}$'
def ci(a,b):return f'$[{float(a):+.4f},{float(b):+.4f}]$'
def pct(x):return f'{100*float(x):.1f}'
def group(t):return TASK[t]
def development():
    dev()
    teachers=table(RES/'teacher_dev.csv')
    bounds=table(RES/'bound.csv')
    gate=load(D/'teacher_gate.json')
    audit={r['width']:r for r in load(D/'head_audit.json')}
    k=audit[2048]['multiplicity']
    old={(r['task'],r['reference']):r for r in table(C/'results/paired_effects.csv')
         if r['seed']=='mean' and r['method']=='current'}
    assert k==94 and 151644 in audit[2048]['alias_ids'] and 151643 not in audit[2048]['alias_ids']
    pairs={r['task']:r for r in table(RES/'dev_pairs.csv') if r['reference']=='original' and r['variant']=='row'}
    macros=dict(OtherRows=k-1,EqualRows=k,StudentRows=audit[1024]['multiplicity'],
        VocabSize=f"{audit[2048]['vocab']:,}",SmolDrop=number(pairs['smol']['gain']),
        SamDrop=number(pairs['samsum']['gain']),MinPct=math.floor(100*min(float(r['bias_recovery']) for r in bounds)),
        FitSmol=f"{gate['smol']['training_targets']:,}",FitSam=f"{gate['samsum']['training_targets']:,}",
        OldSmol=diff(old['smol','gate']['nll_gain']),OldSam=diff(old['samsum','gate']['nll_gain']))
    tex('measures','\n'.join(r'\newcommand{'+chr(92)+x+'}{'+str(y)+'}' for x,y in macros.items()))
    rows=[['Task','Teacher','NLL','Non-final','End','$H$','$L_{-}$',r'Top-1 \%']]
    for r in teachers:
        if r['task']=='samsum' and r['variant']=='original':rows.append([])
        rows.append([TASK[r['task']] if r['variant']=='original' else '',NAME[r['variant']],
            *[number(r[k]) for k in ('total','nonfinal','marker','hazard','conditional')],pct(r['top1'])])
    text=tab('dev','Full development sets. Non-final and End use different denominators. Top-1 requires a strict maximum at the gold ending. It is not a generation stop rate.', 'llrrrrrr',rows)

    sm,sa=bounds
    assert [r['task'] for r in bounds]==list(TASKS)
    assert all(float(r['row_gap'])<0<float(r['old_gap']) for r in bounds)
    assert float(sm['conditional_bound'])>float(sm['ce_dev']) and float(sa['conditional_bound'])<float(sa['ce_dev'])
    def both(key,formatter=number):return ' and '.join(formatter(r[key]) for r in bounds)
    def intervals(r):return ci(r['lo'],r['hi'])
    text+='\n'+r'''Table~\ref{tab:dev} separates two effects that would otherwise be easy to confuse. The end marker occupies '''+both('end_fraction',lambda x:f'{100*float(x):.2f}'+r'\%')+r''' of the targets on Smol and SAMSum. The original teacher has higher NLL than the corresponding mean CE endpoint ('''+both('ce_dev')+r'''). At the observed conditional word losses, Eq.~\ref{eq:floor} gives lower bounds of '''+both('conditional_bound')+r'''. The constraint alone suffices to keep the Smol teacher behind CE at this conditional loss. On SAMSum the bound falls below CE. The actual marker loss, not the bound alone, explains that ranking.

Row lowers NLL by \SmolDrop{} (95\% document interval '''+intervals(pairs['smol'])+r''') and \SamDrop{} ('''+intervals(pairs['samsum'])+r'''). Both teachers now outrank their CE students. In contrast, exchanging the two stop logits increases loss. This is not just a case of putting the right probability on the other accepted stop ID.

The fitted intercepts are '''+both('offset')+r''' logits. Bias recovers '''+both('bias_recovery',lambda x:pct(x)+r'\%')+r''' of the respective gains from Row and has higher top-1 accuracy on the gold endings. Row has lower total loss because it assigns less probability to stopping too early. Both increase ordinary non-final NLL slightly. The conditional word loss remains the same: the fitted parameters change the binary decision in Eq.~\ref{eq:binary}, not the ranking of other tokens.'''
    tex('teacher',text)

def completed(teachers,pairs,students,effects,done):
    p={(r['task'],r['contrast']):r for r in effects if r['seed']=='mean'}
    teacher={(r['task'],r['variant']):r for r in teachers}
    def avg(t,m,kind,key):
        g=[float(x[key]) for x in students if (x['task'],x['method'],x['teacher'])==(t,m,kind)]
        assert len(g)==(1 if t=='smol' and kind=='row' else 3)
        return np.mean(g)
    def interval_for(q,k):return ci(q[k+'_lo'],q[k+'_hi'])
    rows=[['Task','Version','NLL','Non-final','End','R-L','Length','Cap','Empty']]
    for t in TASKS:
        if t=='samsum':rows.append([])
        for v in VARIANTS:
            r=teacher[t,v]
            rows.append([TASK[t] if v=='original' else '',NAME[v],*[number(r[k]) for k in
                ('total','nonfinal','marker','rougeL')],f"{r['length']:.1f}",
                *[round(r[k]*128) for k in ('truncated','empty')]])
    held=tab('held','Teacher test results. Likelihood uses all references. Generation uses 128 matched prompts per task, not the historical 801. Cap and Empty are counts.', 'llrrrrrrr',rows).replace(r'\centering\small',r'\centering\small\setlength{\tabcolsep}{2.5pt}')
    for t in TASKS:
        x=teacher[t,'original'];y=teacher[t,'row']
        ce=lambda k:avg(t,'ce','none',k)
        flag=x['total']>ce('nll') and x['nonfinal']<ce('nonfinal')
        pair=next(r for r in pairs if (r['task'],r['reference'],r['variant'])==(t,'original','row'))
        held+='\n\n'+f"On {TASK[t]}, the original teacher has full and non-final losses of {number(x['total'])} and {number(x['nonfinal'])}, against {number(ce('nll'))} and {number(ce('nonfinal'))} for CE. The predicted reversal "+('holds' if flag else 'does not hold')+'. '
        held+=f"Row changes teacher ROUGE-L by {diff(pair['delta_RL'])} (95\\% document interval {ci(pair['RL_lo'],pair['RL_hi'])}). "
        held+=f"Relative to Bias, Row changes teacher NLL by {diff(y['total']-teacher[t,'bias']['total'])}."
    tex('heldout',held)

    students_table=[['Task','Loss','NLL','R-L','42','123','456','Mean','SD','h']]
    for t in ('samsum','smol'):
        if (t,'repair_gate') not in p:continue
        if len(students_table)>1:students_table.append([])
        for i,m in enumerate(('kd','gate','current') if t=='samsum' else ('gate','current')):
            k='repair_'+m
            q=p[t,k];by={r['seed']:r for r in effects if r['task']==t and r['contrast']==k}
            def v(key):return avg(t,m,'row',key)
            students_table.append([TASK[t] if i==0 else '',NAME[m],number(v('nll')),number(v('rougeL')),
                *[diff(by[s]['gain']) if s in by else '--' for s in SEEDS],diff(q['gain']),
                f"{q['gain_sd']:.5f}" if q['n_seeds']>1 else '--',f"{v('gpu_h'):.2f}"])
    text=r'''\subsection{Downstream change under the same correction}
We fixed the selection schedule before the new student runs and locked every selected checkpoint before test scoring. We compare each objective against itself using the original teacher. Positive gain means that Row lowered student NLL. A separate interaction measures how much the Gate minus Current difference changed. These are effects of replacing the teacher distribution for a whole training run, not of a change confined to the final training positions.
'''
    text+=tab('studentchanges','Students trained with Row. Scores are test means. Seed columns and Mean are paired NLL gains relative to the same loss with the original teacher. SD is across starts; h is mean charged training time.', 'llrrrrrrrr',students_table).replace(r'\centering\small',r'\centering\scriptsize\setlength{\tabcolsep}{2.2pt}')
    rls=[['Task','Method',r'$\Delta$R-L','Document interval','Length','Empty', 'Cap']]
    for t in ('samsum','smol'):
        if (t,'repair_gate') not in p:continue
        if len(rls)>1:rls.append([])
        for i,m in enumerate(('kd','gate','current') if t=='samsum' else ('gate','current')):
            q=p[t,'repair_'+m]
            rls.append([TASK[t] if i==0 else '',NAME[m],diff(q['delta_RL']),interval_for(q,'delta_RL'),
                f"{avg(t,m,'row','length'):.1f}",pct(avg(t,m,'row','empty')),pct(avg(t,m,'row','truncated'))])
    text+='\n'+tab('generation','Student generation with Row. R-L change is relative to the same objective under the original teacher. Length excludes the stop; Empty and Cap are percentages.', 'llrrrrr',rls)
    base=p['samsum','original_gate_minus_current'];now=p['samsum','row_gate_minus_current']
    interaction=p['samsum','change_in_gate_minus_current']
    assert now['n_seeds']==3
    text+='\n\n'+f"On SAMSum, Gate minus Current test NLL moves from {diff(base['gain'])} to {diff(now['gain'])} (SD {now['gain_sd']:.5f}; {now['gain_positive']}/3 positive). The paired change is {diff(interaction['gain'])} (SD {interaction['gain_sd']:.5f}; document interval {interval_for(interaction,'gain')}). "
    text+=f"In the new comparison, the contributions of non-final and final positions to Gate minus Current are {diff(now['nonfinal_part'])} and {diff(now['marker_part'])} nats per response token, respectively."
    kd=p['samsum','repair_kd']
    a,b=[p['samsum','repair_kd_minus_repair_'+m] for m in ('gate','current')]
    h3=kd['gain']>0 and min(a['gain'],b['gain'])>0
    clause='The mean changes follow the predicted ordering' if h3 else 'The mean changes do not support the predicted ordering'
    text+='\n\n'+f"The signed change for ordinary KD is {diff(kd['gain'])} relative to its original teacher. Subtracting the corresponding gains of Gate and Current gives {diff(a['gain'])} and {diff(b['gain'])}, respectively (positive in {a['gain_positive']}/3 and {b['gain_positive']}/3 seeds). {clause}. "
    text+=f"Relative to CE, ordinary KD with Row has a signed NLL gain of {diff(p['samsum','row_ce_minus_kd']['gain'])}. A benefit from changing teachers need not be a benefit over CE."

    if ('smol','repair_gate') in p:
        text+='\n\n'+f"The single Smol sensitivity pair at student seed 42 yields Gate minus Current {diff(p['smol','row_gate_minus_current']['gain'])} with Row. The paired change from the same seed is {diff(p['smol','change_in_gate_minus_current']['gain'])}. This is not a second three-seed replication."
    else:text+='\n\nThe remaining budget did not admit the optional Smol pair. No Smol student used Row.'
    tex('transfer',text)
    conclusion=f"On SAMSum, the NLL gain for ordinary KD is {diff(kd['gain'])} nats per token (original minus corrected), compared with {diff(p['samsum','repair_gate']['gain'])} for Gate and {diff(p['samsum','repair_current']['gain'])} for Current."
    tex('summary',conclusion)
    tex('closing',f"{clause} for ordinary and selective KD on SAMSum. The signed change in the gap between selective objectives is {diff(interaction['gain'])} nats per token. Teacher likelihood, the ability to stop, and student transfer should be audited separately.")
    new=[r for r in students if r['teacher']=='row']
    assert all(float(r['nonfinite'])==0 for r in new)
    tex('resources',f"The additional study used {done['hours']:.2f} GPU hours, including {done['training_hours']:.2f} for calibration, checks and training. The rest covers evaluation and rescoring. The clipping fraction across the {len(new)} new continuations ranges from {pct(min(r['clip'] for r in new))} to {pct(max(r['clip'] for r in new))}\\%. All logged updates were finite.")
    lines=['# 结束标记与蒸馏：锁定后结果','','新实验先由开发集决定是否训练，学生检查点全部锁定后才做本轮测试。旧任务测试此前已读过。','',
           '|任务|教师|测试 NLL|非末位置|末标记|条件词损失|ROUGE-L|触顶/128|',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in teachers:
        lines.append(f"|{r['task']}|{r['variant']}|{r['total']:.6f}|{r['nonfinal']:.6f}|{r['marker']:.6f}|{r['conditional']:.6f}|{r['rougeL']:.5f}|{round(128*r['truncated'])}|")
    lines+=['','教师生成仅前 128 篇，不与历史 801 篇合并。NLL 使用全测试集。','',
        '学生差值：repair 为同一方法旧教师 NLL 减新教师 NLL；gate_minus_current 为 Gate 减 Current；change 为新差减旧差。ROUGE-L 数值方向相反，正值有利于后者。','',
        '|任务|对照|NLL 差|样本 SD|正向|ROUGE-L 差 [文档区间]|',
        '|---|---|---:|---:|---:|---:|']
    for (t,k),r in p.items():
        sd='—' if r['gain_sd']=='' else f"{r['gain_sd']:.6f}"
        lines.append(f"|{t}|{k}|{r['gain']:+.6f}|{sd}|{r['gain_positive']}/{r['n_seeds']}|{r['delta_RL']:+.6f} [{r['delta_RL_lo']:+.6f}, {r['delta_RL_hi']:+.6f}]|")
    lines+=['',('按三种子均值，普通 KD 获得正改善且超过两种选择性策略。' if h3 else '按三种子均值，不支持普通 KD 会比两种选择性策略获益更多。'),
            '不同目标的系数并不完全相同。文档区间不代替训练种子变异。Smol 的单种子补充若获准只作敏感性分析。不要将教师损失改善解释为等量的学生改善。','',
            f"本阶段 {done['hours']:.5f} GPU h；含上阶段累计 {39.777550351685946+done['hours']:.5f}/60。原始失败与所有重试均计入。所有新学生训练的非有限比例为零。保留 CLIP_SATURATION_WARNING。"]
    (RES/'SUMMARY_ZH.md').write_text('\n'.join(lines)+'\n')
