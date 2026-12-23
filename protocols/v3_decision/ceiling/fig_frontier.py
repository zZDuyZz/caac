"""Figure 9 from frontier.json. Usage: python fig_frontier.py OUT_DIR"""
import json,os,sys,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE=os.path.dirname(os.path.abspath(__file__))
d=json.load(open(os.path.join(HERE,'frontier.json')));E=[100*e for e in d['eps']]
plt.rcParams.update({'font.family':'serif','font.size':8,'axes.linewidth':0.6,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(3.03,1.8))
C={'R3 (dollars)':'#0072B2','R2 (dollars)':'#009E73','R1 (tokens x params)':'#D55E00','R1 (raw tokens)':'#D55E00'}
L={'R3 (dollars)':'R3, dollars','R2 (dollars)':'R2, dollars','R1 (tokens x params)':'R1, tokens × params','R1 (raw tokens)':'R1, raw tokens'}
for k in C:
    ax.plot(E,[100*v for v in d[k]],color=C[k],lw=1.4,ls='--' if 'raw' in k else '-',label=L[k])
pts=[('R1 (tokens x params)',5,32),('R2 (dollars)',2,50),('R3 (dollars)',2,40)]
for k,e,s in pts:
    ax.plot([e],[s],'o',ms=4.5,color=C[k],mec='white',mew=0.6,zorder=5)
ax.axhline(20,color='0.45',lw=0.6,ls=':')
ax.text(10,21.5,'$s=20\\%$',ha='right',va='bottom',fontsize=7,color='0.35')
ax.set_xlim(0,10);ax.set_ylim(0,105)
ax.set_xlabel('tolerance $\\varepsilon$ (points of excess error)');ax.set_ylabel('saving (%)')
for sp in ('top','right'): ax.spines[sp].set_visible(False)
ax.legend(frameon=False,fontsize=6.5,loc='lower center',bbox_to_anchor=(0.5,1.0),ncol=2,handlelength=2.2,columnspacing=1.2)
fig.tight_layout(pad=0.3)
fig.savefig(os.path.join(sys.argv[1] if len(sys.argv)>1 else '.','F9_ceiling.pdf'))
