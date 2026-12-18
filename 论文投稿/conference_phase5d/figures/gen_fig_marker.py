"""Fixed-panel decomposition of development loss. No model calls."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RES=ROOT/'research/experiments/phase5d_boundary_channel/results'

def read(name):
    with (RES/name).open() as f:return list(csv.DictReader(f))

def plot():
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','font.size':9,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.linewidth':.6,'hatch.linewidth':.65})
    scores={(r['task'],r['variant']):r for r in read('teacher_dev.csv')}
    refs={r['task']:float(r['ce_dev']) for r in read('bound.csv')}
    fig,axes=plt.subplots(1,2,figsize=(5.0,2.32),sharey=True)
    fig.subplots_adjust(left=.148,right=.989,bottom=.25,top=.72,wspace=.20)
    for i,(ax,t,name) in enumerate(zip(axes,('smol','samsum'),('SmolTalk2','SAMSum'))):
        ax.set_axisbelow(True);ax.grid(axis='x',lw=.5,color='#dce1e3')
        ax.set_title(name,loc='left',fontsize=9.6,fontweight='semibold',pad=5)
        ax.set_xlim(0,(.85,1.82)[i])
        ax.set_xticks(([0,.2,.4,.6,.8],[0,.4,.8,1.2,1.6])[i])
        ax.set_yticks([2,1,0],['Original','Bias','Row'])
        ax.tick_params(axis='y',length=0);ax.tick_params(axis='x',length=2,pad=3,labelsize=8.5)
        for j,v in zip((2,1,0),('original','bias','row')):
            r=scores[t,v]
            a,b,n=[float(r[k]) for k in ('nonfinal_share','marker_share','total')]
            assert abs(a+b-n)<1e-6
            ax.barh(j,a,.54,color='#0072B2',alpha=.82)
            ax.barh(j,b,.54,left=a,color='#E69F00',edgecolor='#794600',linewidth=.3,hatch='////')
            ax.text(max(n,refs[t])+.014*(i+1),j,f'{n:.3f}',va='center',fontsize=8)
        ax.axvline(refs[t],color='#292f38',ls=(0,(3,2)),lw=1.1)
    fig.legend(handles=[Patch(color='#0072B2',alpha=.82,label='Non-final positions'),
                Patch(facecolor='#E69F00',edgecolor='#794600',hatch='////',label='Final marker'),
                Line2D([],[],lw=1,color='#292f38',ls='--',label='CE student')],
                ncol=3,frameon=False,loc='upper center',fontsize=8,columnspacing=1.4,handlelength=1.5)
    fig.text(.55,.044,'Development NLL (nats per response token)',ha='center',fontsize=9)
    fig.savefig(HERE/'marker.pdf',metadata={'CreationDate':None,'ModDate':None})
    out=ROOT/'outputs/phase5d/qa';out.mkdir(parents=True,exist_ok=True)
    fig.savefig(out/'marker.png',dpi=300)
    plt.close(fig)

if __name__=='__main__':plot()
