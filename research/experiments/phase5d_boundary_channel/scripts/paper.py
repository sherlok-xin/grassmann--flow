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
        if (RES/'prefix_audit.json').exists():
            assert y['total']<ce('nll')<x['total'] and x['nonfinal']<ce('nonfinal')
    if (RES/'prefix_audit.json').exists():
        audit=load(RES/'prefix_audit.json')
        def both(fn):return ' and '.join(str(fn(r)) for r in audit)
        def score(k):return both(lambda r:number(avg(r['task'],'ce','none',k)))
        def delta(r,ref,k):
            return next(x[k] for x in pairs if (x['task'],x['reference'],x['variant'])==(r['task'],ref,'row'))
        held+='\n\n'+r'''The same reversal holds on test (Table~\ref{tab:held}). The CE students score '''+score('nll')+''' on Smol and SAMSum, respectively, but '''+score('nonfinal')+''' at non-final positions. The original teacher loses the first comparison and wins the second on both tasks. Row reduces full teacher NLL by '''+both(lambda r:number(delta(r,'original','gain')))+''' relative to Original, but by only '''+both(lambda r:number(delta(r,'bias','gain')))+''' relative to Bias (Table~\\ref{tab:teacherci}).

Swap changes the loss of the labeled stop substantially without changing a single decoded response. Both IDs still terminate generation. Conversely, the entire ROUGE-L gain from Row comes from ending the original output earlier. After removing the stop ID, every Row output is an exact token prefix of its original. This follows for greedy decoding whenever the correction leaves the winning non-stop ID unchanged and can only advance the first stop. We checked the prefix relation directly because the offset need not always be positive.'''
        rows=[['Task','Fit','P','R','Own','Other',r'$\Delta$','95\\% interval']]
        for r in audit:
            if r['task']=='samsum':rows.append([])
            for v in ('bias','row'):
                q=r['variants'][v]
                rows.append([TASK[r['task']] if v=='bias' else '',NAME[v],
                    *[f"{q[k]:.3f}" for k in ('precision','recall','own','rotated')],
                    f"{q['difference']:+.3f}",ci(*q['ci95'])])
        held+='\n\n'+tab('prefix','Teacher prefix replay (post hoc). P and R are mean ROUGE-L precision and recall. Own and Other are mean document F1 using the fitted length of the same prompt or another prompt, respectively. Intervals are for Own minus Other.', 'llrrrrrr',rows).replace(r'\centering\small',r'\centering\small\setlength{\tabcolsep}{2.5pt}')
        held+='\n\n'+r'''Would any similar length work? In a post hoc replay, we cut each original token sequence at the length chosen for each of the other 127 prompts in turn (Table~\ref{tab:prefix}). We use all available tokens if the assigned length exceeds the original output ('''+both(lambda r:r['variants']['row']['length_clamped'])+''' of 16,256 length assignments for Row; counts match for Bias). Each bootstrap draw resamples documents and recomputes both their roles, as sources of prefixes and of lengths.

Matching the length to the prompt matters, even though the fitted output never adds a word. On SAMSum, Row increases mean precision from '''+number(audit[1]['variants']['original']['precision'])+''' to '''+number(audit[1]['variants']['row']['precision'])+''' but reduces recall from '''+number(audit[1]['variants']['original']['recall'])+''' to '''+number(audit[1]['variants']['row']['recall'])+'''. Even a constant offset acts on context-dependent logits: Bias and Row produce identical text on '''+both(lambda r:r['same_bias_row_text'])+''' of the 128 prompts, respectively. These comparisons measure overlap, not the factual value of the discarded text.'''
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
We locked all checkpoints by development NLL before scoring the new runs on test. Table~\ref{tab:studentchanges} compares each objective under the two teachers. The interaction is the change in the Gate minus Current gap. The intervention affects the entire training run, not just the final positions.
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
    kd=p['samsum','repair_kd']
    a,b=[p['samsum','repair_kd_minus_repair_'+m] for m in ('gate','current')]
    h3=kd['gain']>0 and min(a['gain'],b['gain'])>0
    original=p['samsum','original_ce_minus_kd']
    after=p['samsum','row_ce_minus_kd']
    cur=p['samsum','row_ce_minus_current']
    ci_ref=r" (Table~\ref{tab:studentci})" if (RES/'prefix_audit.json').exists() else ""
    text+='\n\n'+f"On SAMSum, Gate minus Current NLL{ci_ref} changes from {diff(base['gain'])} to {diff(now['gain'])} (SD {now['gain_sd']:.5f}). The paired shift is {diff(interaction['gain'])} (SD {interaction['gain_sd']:.5f}; 95\\% document interval {interval_for(interaction,'gain')}). "
    text+=f"Ordinary KD gains {diff(kd['gain'])} from changing teachers. This exceeds the corresponding gains for Gate and Current by {diff(a['gain'])} and {diff(b['gain'])}, respectively. "
    if (RES/'prefix_audit.json').exists():
        assert h3 and a['gain_positive']==b['gain_positive']==3
        assert original['gain_positive']==base['gain_positive']==0
        assert after['gain_positive']==now['gain_positive']==cur['gain_positive']==3
        raw=[r for r in effects if r['seed']!='mean']
        shifts=[r for r in raw if r['task']=='samsum' and r['contrast'] in ('repair_kd','repair_gate','repair_current')]
        prior=[r for r in raw if r['contrast']=='original_ce_minus_kd']
        assert len(shifts)==9 and all(r['gain']>0>r['nonfinal_part'] for r in shifts)
        assert len(prior)==6 and all(r['gain']<0<min(r['nonfinal_part'],r['conditional_part']) for r in prior)
        assert all(p['samsum','repair_'+m]['delta_RL_lo']<p['samsum','repair_'+m]['delta_RL']<0<
                   p['samsum','repair_'+m]['delta_RL_hi'] for m in ('kd','gate','current'))
        text+='Both comparisons hold for all three seeds, as predicted. The KD coefficient differs across objectives, so this is a comparison of fixed recipes.'
        rows=[['Task','Contrast','Teacher','Full','Earlier','End',r'$H$',r'$(1-\rho)L_-$']]
        for t,lab,kind,key in [
            ('smol','CE $-$ KD','Original','original_ce_minus_kd'),
            ('samsum','CE $-$ KD','Original','original_ce_minus_kd'),
            ('samsum','','Row','row_ce_minus_kd'),
            ('samsum','Gate $-$ Current','Original','original_gate_minus_current'),
            ('samsum','','Row','row_gate_minus_current'),
            ('samsum','','Shift','change_in_gate_minus_current'),
            *[('samsum',NAME[m],'Orig. $-$ Row','repair_'+m) for m in ('kd','gate','current')]]:
            if key in ('original_gate_minus_current','repair_kd'): rows.append([])
            q=p[t,key]
            rows.append([TASK[t] if len(rows) in (1,2) else '',lab,kind,
                        *[f"{1000*q[k]:+.3f}" for k in ('gain','nonfinal_part','marker_part','hazard_part','conditional_part')]])
        text+='\n\n'+tab('parts',r'Student test NLL differences in $10^{-3}$ nats per target, averaged over three starts. Only the first row is Smol. Earlier plus End and the last two columns each sum to Full up to rounding. Shift is the Row gap minus the original gap. The last block compares teachers within each loss.', 'lllrrrrr',rows).replace(r'\centering\small',r'\centering\scriptsize\setlength{\tabcolsep}{2.5pt}')
        text+='\n\n'+r'''\subsection{Why the sign changes}
With the original teacher, ordinary KD lowers loss on non-final targets and on words conditional on not ending in all six pairs. In each pair the penalty on the last target more than cancels the first gain (Table~\ref{tab:parts}). On SAMSum, changing the teacher reverses the sign of KD relative to CE in all three runs. Current also improves over CE by '''+diff(cur['gain'])+f" (SD {cur['gain_sd']:.5f})."+r'''

The two decompositions answer different questions. In all nine SAMSum comparisons within an objective, Row improves full student NLL but worsens non-final NLL. That does not imply worse relative word probabilities. Placing more mass on the stop competes with the gold word at earlier positions. Conditional on not stopping, KD and Current actually improve, while the mean change for Gate is close to zero. The fixed-prefix invariance applies to the teacher, not to a student retrained on its probabilities.

The selective ranking also reverses for all three starts. Even with the original teacher, Current beats Gate at non-final positions on average, but loses more at the end. With Row it wins on both components. This accounting does not identify which training positions caused the changes.'''
        text+='\n\n'+r'''The increase in teacher ROUGE-L does not carry over to the students. All three SAMSum means decline relative to training under the original teacher, and all three paired intervals include zero (Table~\ref{tab:generation}).'''
    if ('smol','repair_gate') in p:
        text+='\n\n'+f"At Smol seed 42, Gate minus Current NLL is {diff(p['smol','row_gate_minus_current']['gain'])} with Row, a shift of {diff(p['smol','change_in_gate_minus_current']['gain'])}. "
        if (RES/'prefix_audit.json').exists():
            text+="The ranking does not flip. Current loses ROUGE-L despite a small NLL improvement. This pair is a sensitivity check, not a three-seed replication."
    tex('transfer',text)
    tex('summary',f"On SAMSum, the mean student gain over cross-entropy training changes from {diff(original['gain'])} to {diff(after['gain'])} nats per token. All three seeds reverse sign. Two selective distillation rules also exchange rank. Teacher ROUGE-L rises sharply, yet the corrected teacher only shortens its greedy outputs and we see no corresponding gain in student ROUGE-L.")
    tex('closing',f"On SAMSum, this change reverses the sign of ordinary distillation and shifts the gap between two selective objectives by {diff(interaction['gain'])} nats per token. Neither result establishes better generated summaries. Checking the stop token can change the diagnosis of negative transfer before choosing a new distillation loss.")
    new=[r for r in students if r['teacher']=='row']
    assert all(float(r['nonfinite'])==0 for r in new)
    if (RES/'prefix_audit.json').exists():
        updates=[load(RUNS/r['run']/'summary.json')['steps'] for r in new]
        assert all(r['clip']==1 and r['step']==u for r,u in zip(new,updates))
        fit_h=sum(float(r['charge_h']) for r in table(RES/'budget.csv') if r['job'].startswith('fit_'))
        compute=f"The two teacher calibration jobs, including their development checks, together cost {fit_h:.3f} GPU hours. All {sum(updates):,} updates in the {len(new)} new student runs were finite and clipped. Every run selected its terminal checkpoint."
    else:compute=''
    resources=f"The additional study used {done['hours']:.2f} GPU hours, including {done['training_hours']:.2f} for calibration, checks and training. The rest covers evaluation and rescoring. "+compute
    if (RES/'prefix_audit.json').exists():
        resources+='\n\n'+r'''\section{Paired Uncertainty on Test}
The intervals below condition on the selected models. We resample documents, not tokens. For student comparisons we average within document across the three paired starts before resampling. For teacher comparisons we score all references for NLL but use the same 128 prompts per task for generation. Each interval is marginal; it does not account for a search across endpoints.
'''
        rows=[['Task', 'Compare to','NLL gain','95\\% interval',r'$\Delta$R-L','95\\% interval']]
        for t in TASKS:
            for ref in ('original','bias'):
                r=next(x for x in pairs if (x['task'],x['reference'],x['variant'])==(t,ref,'row'))
                rows.append([TASK[t] if ref=='original' else '',NAME[ref],diff(r['gain']),ci(r['lo'],r['hi']),
                    diff(r['delta_RL']),ci(r['RL_lo'],r['RL_hi'])])
        compact=r'\centering\scriptsize\setlength{\tabcolsep}{2pt}'
        resources+=tab('teacherci','Teacher comparisons. Positive values favor Row. Its gain over Bias in NLL is small but consistent across resampled documents. Neither task shows a clear ROUGE-L advantage over Bias.', 'llrrrr',rows).replace(r'\centering\small',compact)
        rows=[['Contrast','Teacher','42','123','456','SD','95\\% interval']]
        for target,key in [('CE $-$ KD','ce_minus_kd'),('Gate $-$ Current','gate_minus_current')]:
            for kind in ('original','row'):
                name=kind+'_'+key;q=p['samsum',name]
                seq=[x['gain'] for x in effects if x['task']=='samsum' and x['contrast']==name and x['seed']!='mean']
                rows.append([target if kind=='original' else '',NAME[kind],
                             *map(diff,seq),f"{q['gain_sd']:.5f}",interval_for(q,'gain')])
        resources+='\n'+tab('studentci','SAMSum student NLL contrasts. SD measures variation across paired starts. The interval is for the mean difference over resampled dialogues.', 'llrrrrr',rows).replace(r'\centering\small',compact)
    tex('resources',resources.replace('[htbp]','[!htbp]'))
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
            '这里比较的是同一目标换教师的收益，不是说 KD 的绝对 NLL 最好。不同目标的系数并不完全相同。文档区间不代替训练种子变异。Smol 补充仅 seed 42。','',
            f"SAMSum 普通 KD 相对 CE 从 {original['gain']:+.6f} 到 {after['gain']:+.6f}；Gate 减 Current 从 {base['gain']:+.6f} 到 {now['gain']:+.6f}。两项排序均逐种子反转。",
            "9 组同损失换教师对照均改善全响应 NLL、损害非末位置 NLL。按是否停止分解，KD 和 Current 的条件词项仍有改善。三种目标的平均 ROUGE-L 均下降，三个文档区间均包含零。",
            "事后前缀回放见 prefix_audit.json。教师输出缩短与学生生成改善是两个不同问题。",'',
            f"本阶段 {done['hours']:.5f} GPU h；含上阶段累计 {39.777550351685946+done['hours']:.5f}/60。原始失败与所有重试均计入。所有新学生训练的非有限比例为零。保留 CLIP_SATURATION_WARNING。"]
    (RES/'SUMMARY_ZH.md').write_text('\n'.join(lines)+'\n')
