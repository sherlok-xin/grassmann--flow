"""Render a fully vector figure from the published paired contrasts; no model access."""
import os
from evidence import OUT, PAPER, EXP, csvrows

def plot(folder):
    os.environ.setdefault('MPLCONFIGDIR',str(OUT/'mpl-cache'))
    import matplotlib as mpl
    mpl.use('Agg')
    import matplotlib.pyplot as plt
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,
                         'axes.linewidth':.6,'xtick.major.width':.65,'text.color':'#202d39'})
    data=csvrows(folder/'paired_effects.csv')
    fig,axes=plt.subplots(1,2,figsize=(5.68,2.64),sharey=True)
    fig.subplots_adjust(left=.23,right=.98,wspace=.19,top=.83,bottom=.17)
    panels=[('NLL gain (nats / token)','nll_gain','nll_doc_lo','nll_doc_hi',[-.003,0,.003,.006],(-.0036,.0082)),
            ('ROUGE-L difference','delta_rouge','lower_doc_ci','upper_doc_ci',[-.005,0,.005,.010],(-.0061,.011))]
    for ax,(title,key,low,high,ticks,limits) in zip(axes,panels):
        ax.set_title(title,fontsize=9.2,pad=8,weight='medium')
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#78818b')
        ax.set_xlim(limits);ax.set_ylim(-.58,6.48)
        ax.tick_params(axis='y',length=0);ax.set_yticks([])
        ax.set_xticks(ticks,[format(v,'.3f').replace('-','−') if v else '0' for v in ticks],fontsize=7.3)
        ax.tick_params(axis='x',length=2.3,pad=4)
        ax.axvline(0,color='#646a75',lw=.85,zorder=0)
        ax.axhline(2.87,color='#cfd5db',lw=.65,zorder=0)
        for k,(m,ref,label) in enumerate([('gate','ce','Gate vs. CE'),('current','ce','Current vs. CE'),
                                           ('current','gate','Current vs. Gate')]):
            for j,(t,task,color) in enumerate([('smol','Smol','#006da3'),('samsum','SAMSum','#be5300')]):
                y=5.59-k*1.02-j*3.52
                rows=[r for r in data if (r['task'],r['method'],r['reference'])==(t,m,ref)]
                assert [r['seed'] for r in rows]==['42','123','456','mean']
                r=rows[-1];lo,hi=float(r[low]),float(r[high])
                seeds=[float(x[key]) for x in rows[:3]]
                assert limits[0]<min(seeds+[lo])<=max(seeds+[hi])<limits[1]
                if ax==axes[0]:
                    if k==0:ax.text(-.045,y+.57,task,ha='right',va='center',fontsize=8.3,
                                    color=color,weight='bold',transform=ax.get_yaxis_transform())
                    ax.text(-.045,y,label,ha='right',va='center',transform=ax.get_yaxis_transform(),fontsize=7.6)
                ax.hlines(y,lo,hi,color=color,lw=1.45)
                ax.vlines([lo,hi],y-.115,y+.115,color=color,lw=.85)
                ax.plot(float(r[key]),y,marker='D',markersize=4.7,mfc=color,mec='white',mew=.55)
                ax.scatter(seeds,[y-.26]*3,facecolors='none',edgecolors=color,s=9,linewidths=.65)
    out=PAPER/'figures';out.mkdir(exist_ok=True)
    fig.savefig(out/'paired.pdf',metadata={'Creator':'paired_plot.py','CreationDate':None})
    fig.savefig(OUT/'paired_check.png',dpi=240)
    plt.close(fig)

if __name__=='__main__':plot(EXP/'results')
