import json,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter,FixedLocator,FuncFormatter,NullLocator
R=json.load(open('/path/to/work/a2/need_final.json'))
plt.rcParams.update({'font.size':7,'font.family':'serif','pdf.fonttype':42,'axes.linewidth':.6})
f,a=plt.subplots(figsize=(3.2,1.75))
for K,ls,m,c in((1,'-','o','#111'),(10,'--','s','#2a6fbb'),(50,'-.','^','#c8501e'),(200,':','d','#7a4fa3')):
    q=sorted((r['eps'],r['n']) for r in R if r['K']==K and r['theta']==.10);a.plot(*zip(*q),ls=ls,marker=m,color=c,lw=1.1,ms=3.5,label=f'$|\\Pi|={K}$')
a.set_xscale('log');a.set_yscale('log');a.axhline(1319,color='#777',lw=.6,ls=':');a.text(.0198,1390,'GSM8K test (1,319)',fontsize=6,color='#555')
a.xaxis.set_major_locator(FixedLocator([.02,.03,.05,.10]));a.xaxis.set_minor_locator(NullLocator());a.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.2f}'))
a.yaxis.set_major_locator(FixedLocator([500,1000,2000,5000,10000,20000]));a.yaxis.set_minor_locator(NullLocator());a.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{int(y):,}'))
a.set_ylim(350,32000);a.grid(color='#e4e4e4',lw=.4);a.set_axisbelow(True);a.set_xlabel('margin $\\varepsilon$');a.set_ylabel('questions needed')
for s in('top','right'):a.spines[s].set_visible(False)
a.legend(fontsize=6,frameon=False,ncol=2,loc='upper right',handlelength=2.4,borderpad=0,columnspacing=.8)
f.tight_layout(pad=.3);f.savefig('/path/to/work/paper/caac_paper/figures/F5_sens.pdf');f.savefig('/path/to/work/a2/fig3.png',dpi=200)
