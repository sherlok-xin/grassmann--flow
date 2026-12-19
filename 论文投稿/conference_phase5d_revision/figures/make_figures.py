from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D

OUT=Path(__file__).parent
D=json.loads((OUT/'figure_data.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':9.5,'axes.labelsize':9,
    'xtick.labelsize':9,'ytick.labelsize':9,'legend.fontsize':9,'axes.spines.top':False,'axes.spines.right':False,
    'axes.linewidth':0.7,'xtick.major.width':0.6,'ytick.major.width':0.6,'pdf.fonttype':42,'ps.fonttype':42,
    'svg.fonttype':'none','savefig.facecolor':'white','figure.facecolor':'white','mathtext.fontset':'dejavusans'})
BLUE='#0072B2';TEAL='#009E73';ORANGE='#D55E00';GOLD='#E69F00';INK='#243444';MUTED='#64707D';GRID='#DFE5EA'

def save(fig,name):
    for ext in ['pdf','svg']:
        fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',pad_inches=.07)
    fig.savefig(OUT/f'{name}.png',dpi=600,bbox_inches='tight',pad_inches=.07)
    plt.close(fig)

def box(ax,x,y,w,h,face='#F3F6F8',edge=GRID,r=.025,lw=.8):
    p=FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=face,edgecolor=edge,linewidth=lw)
    ax.add_patch(p);return p

def arrow(ax,start,end,color=MUTED,style='-|>',lw=1):
    ax.add_patch(FancyArrowPatch(start,end,arrowstyle=style,mutation_scale=10,color=color,linewidth=lw))

# 1: precise mechanism. Identical rows and a single output-side intervention.
fig=plt.figure(figsize=(5.2,3.55));ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
ax.text(.02,.97,'a  Frozen teacher output head',ha='left',va='top',weight='bold',fontsize=9.5,color=INK)
ax.text(.55,.97,'b  Separate one output',ha='left',va='top',weight='bold',fontsize=9.5,color=INK)
box(ax,.02,.35,.43,.53);box(ax,.55,.35,.43,.53)
ax.text(.235,.83,'Same hidden state $h$',ha='center',color=INK)
rows=[('ID 151644',.73),('ID 151645  (end)',.63),('92 other IDs',.53)]
for text,y in rows:
    isend='end' in text
    box(ax,.045,y,.245,.073,face='#FFF0E7' if isend else '#E7EFF5',edge=ORANGE if isend else '#B4CBDB',r=.012)
    ax.text(.1675,y+.0365,text,ha='center',va='center',fontsize=9,color=INK)
    ax.text(.345,y+.0365,r'$w_0^{\mathsf{T}}h$',ha='center',va='center',color=INK)
ax.text(.235,.467,'94 identical rows → tied logits',ha='center',va='center',fontsize=9,color=INK)
ax.text(.235,.420,r'$p(e\mid h)\leq 1/94$',ha='center',va='center',fontsize=10,color=ORANGE)
ax.text(.235,.373,'First-index argmax excludes $e$',ha='center',va='center',fontsize=9,color=INK)
arrow(ax,(.465,.65),(.535,.65),color=INK,lw=1.2)
ax.text(.765,.80,'Output-only correction',ha='center',weight='bold',color=INK)
ax.text(.765,.70,r"$z'_e=z_e+\delta(h)$",ha='center',fontsize=11,color=ORANGE)
ax.text(.765,.61,r"$z'_v=z_v\quad(v\ne e)$",ha='center',fontsize=10,color=BLUE)
ax.text(.765,.50,r'Bias:  $\delta=b$',ha='center',color=INK)
ax.text(.765,.425,r'Row:  $\delta=b+w^{\mathsf{T}}h/R$',ha='center',color=INK)
box(ax,.02,.035,.96,.25,face='#EDF7F3',edge='#B5DCCC')
ax.text(.045,.24,'c  Invariant at each fixed reference prefix',ha='left',va='top',weight='bold',fontsize=9.2,color=INK)
ax.text(.50,.155,r"$p'(v\mid v\ne e,h)=p(v\mid v\ne e,h)$",ha='center',va='center',fontsize=10.5,color=TEAL)
ax.text(.50,.075,'End-marker probability changes; other-token odds do not.',ha='center',va='center',fontsize=9,color=INK)
save(fig,'fig1_output_constraint')

# 2: teacher likelihood and generation. No inference beyond the measured panels.
fig,axs=plt.subplots(2,2,figsize=(5.2,4.35),gridspec_kw={'height_ratios':[1,1.08]})
fig.subplots_adjust(left=.12,right=.98,bottom=.12,top=.88,wspace=.37,hspace=.52)
colors=[ORANGE,BLUE,TEAL];markers=['o','s','^'];labels=['Original','Bias','Row']
for j,(task,data) in enumerate(D['teacher_test'].items()):
    ax=axs[0,j]
    ax.plot([0,1,2],data['nll'],color='#B7C0C8',lw=1.2,zorder=1)
    for k,(y,c,m) in enumerate(zip(data['nll'],colors,markers)):
        ax.scatter(k,y,s=33,color=c,marker=m,zorder=3)
        ax.annotate(f'{y:.3f}',(k,y),xytext=(0,7 if k==0 else -6),textcoords='offset points',ha='center',va='bottom' if k==0 else 'top',fontsize=9,color=c)
    ax.axhline(data['ce_nll'],color=INK,lw=.9,ls=(0,(3,2)))
    ax.text(.98,data['ce_nll']+(.018 if j==0 else .022),'CE student',transform=ax.get_yaxis_transform(),ha='right',va='bottom',fontsize=9,color=INK)
    ax.set_xlim(-.28,2.28);ax.set_xticks([0,1,2],labels)
    ax.set_ylim((.40,.75) if j==0 else (1.04,1.58))
    ax.set_title(f'{"ab"[j]}  {task}: NLL',loc='left',weight='bold')
    if j==0:ax.set_ylabel('Test NLL (nats / target)')
    ax.grid(axis='y',color=GRID,lw=.6,zorder=0)
    ax=axs[1,j]
    rr=np.asarray(data['rouge_l'])*100
    ax.plot(data['length'],rr,color='#B7C0C8',lw=1.1,zorder=1)
    for k,(x,y,c,m) in enumerate(zip(data['length'],rr,colors,markers)):
        ax.scatter(x,y,s=40 if k==2 else 30,color=c,marker=m,edgecolor='white',linewidth=.5,zorder=3+k)
    ax.annotate('Original',(data['length'][0],rr[0]),xytext=(-6,-13 if j==0 else -9),textcoords='offset points',ha='right',fontsize=9,color=ORANGE)
    if j==0:
        ax.annotate('Bias / Row',(data['length'][2],rr[2]),xytext=(5,7),textcoords='offset points',ha='left',fontsize=9,color=INK)
    else:
        ax.annotate('Bias',(data['length'][1],rr[1]),xytext=(-4,-18),textcoords='offset points',ha='left',fontsize=9,color=BLUE)
        ax.annotate('Row',(data['length'][2],rr[2]),xytext=(8,7),textcoords='offset points',ha='left',fontsize=9,color=TEAL)
    ax.set_xlim(0,145);ax.set_xticks([0,40,80,120]);ax.set_ylim((54,70) if j==0 else (17,51))
    ax.set_xlabel('Mean output length (tokens)')
    if j==0:ax.set_ylabel('ROUGE-L (0–100)')
    ax.set_title(f'{"cd"[j]}  {task}: generation',loc='left',weight='bold')
    ax.grid(color=GRID,lw=.6,zorder=0)
legend=[Line2D([0],[0],color=c,marker=m,lw=0,label=l,markersize=5) for c,m,l in zip(colors,markers,labels)]
fig.legend(handles=legend,ncol=3,loc='upper center',bbox_to_anchor=(.5,1),frameon=False,columnspacing=2)
save(fig,'fig2_teacher_effects')

# 3: waterfall accounting, using all-target denominators from Table 8.
fig,axs=plt.subplots(1,2,figsize=(5.2,2.7),sharey=True)
fig.subplots_adjust(left=.13,right=.98,bottom=.21,top=.84,wspace=.24)
for j,(task,d) in enumerate(D['original_kd_gain_decomposition_millinats'].items()):
    ax=axs[j];up=d['nonfinal'];down=d['end'];total=d['full']
    ax.bar(0,up,color=BLUE,width=.58)
    ax.bar(1,down,bottom=up,color=GOLD,width=.87)
    ax.bar(2,total,color=INK,width=.58)
    ax.plot([.29,.565],[up,up],color=MUTED,lw=.7,ls=(0,(2,2)))
    ax.plot([1.435,1.71],[total,total],color=MUTED,lw=.7,ls=(0,(2,2)))
    ax.text(0,up+.25,f'+{up:.3f}',ha='center',fontsize=9,color=BLUE,weight='bold')
    ax.text(1,up+down/2,f'{down:.3f}',ha='center',va='center',fontsize=9,color=INK,weight='bold')
    ax.text(2,total-.28,f'{total:.3f}',ha='center',va='top',fontsize=9,color=INK,weight='bold')
    ax.axhline(0,color=INK,lw=.8)
    ax.set_xticks([0,1,2],['Non-final\npositions','End\nmarker','Full\nresponse'])
    ax.set_ylim(-3.2,8.2);ax.set_xlim(-.55,2.55);ax.grid(axis='y',color=GRID,lw=.5);ax.set_axisbelow(True)
    ax.set_title(f'{"ab"[j]}  {task}',loc='left',weight='bold')
axs[0].set_ylabel('CE − KD loss (10⁻³ nats / target)')
fig.text(.5,.98,'End-marker loss outweighs non-final gains',ha='center',va='top',fontsize=9,weight='bold',color=INK)
save(fig,'fig3_loss_accounting')

# 4: show every paired seed and reported means, never SD-derived pseudo-CIs.
fig,axs=plt.subplots(1,2,figsize=(5.2,2.8))
fig.subplots_adjust(left=.12,right=.98,bottom=.17,top=.78,wspace=.40)
seedcolors=[BLUE,ORANGE,TEAL];seedmarkers=['o','s','^']
for j,key in enumerate(['ce_minus_kd','gate_minus_current']):
    ax=axs[j];d=D['samsum_paired'][key]
    orig=np.array(d['original'])*1000;row=np.array(d['row'])*1000
    for k in range(3):
        jitter=[-.046,.046,0][k]
        ax.plot([jitter,1+jitter],[orig[k],row[k]],color=seedcolors[k],marker=seedmarkers[k],ms=4.5,lw=1.0,alpha=.95,zorder=3)
    means=np.array(d['reported_means'])*1000
    for x,m in enumerate(means):
        ax.plot([x-.20,x-.095] if x==0 else [x+.095,x+.20],[m,m],color=INK,lw=2.0,zorder=4)
    ax.axhline(0,color=MUTED,lw=.9,ls=(0,(3,2)),zorder=1)
    ax.set_xlim(-.3,1.3);ax.set_xticks([0,1],['Original teacher','Row correction'])
    ax.set_ylim((-4.6,7.5) if j==0 else (-2.85,3.1));ax.grid(axis='y',color=GRID,lw=.5);ax.set_axisbelow(True)
    if j==0:ax.set_yticks([-4,-2,0,2,4,6])
    ax.set_title(['a  KD vs. CE','b  Current vs. Gate'][j],loc='left',weight='bold')
    ax.set_ylabel(['CE − KD NLL','Gate − Current NLL'][j]+'\n(10⁻³ nats / target)')
    label_y=[min(orig)-(.90 if j==0 else .52),max(row)+(.92 if j==0 else .48)]
    for x,m in enumerate(means):
        ax.text(x,label_y[x],f'{m:+.3f}',ha='center',va='center',fontsize=9,weight='bold',color=INK)
handles=[Line2D([0],[0],color=c,marker=m,lw=1,label=f'Seed {s}',ms=4.5) for c,m,s in zip(seedcolors,seedmarkers,D['samsum_paired']['seeds'])]
handles.append(Line2D([0],[0],color=INK,lw=2,label='Reported mean'))
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,1.01),ncol=4,frameon=False,columnspacing=1.0,handlelength=1.3)
fig.text(.5,.89,'SAMSum: two reversals across three paired starts',ha='center',va='center',fontsize=9,weight='bold',color=INK)
save(fig,'fig4_paired_reversals')

print('Created 4 figures: SVG, PDF and 600-dpi PNG for each.')
