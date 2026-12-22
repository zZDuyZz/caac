import json,sys,matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
d=json.load(open(sys.argv[1]))
def rows(o):
    if isinstance(o,list) and o and isinstance(o[0],dict) and 'p_risk_go' in o[0]:return o
    for v in (o.values() if isinstance(o,dict) else o if isinstance(o,list) else []):
        r=rows(v)
        if r:return r
P=rows(d);print(len(P),P[0])
plt.rcParams.update({'font.size':7,'font.family':'serif','pdf.fonttype':42,'axes.linewidth':.5})
f,a=plt.subplots(figsize=(3.03,2.6));G={'q':[],'s':[],'b':[],'u':[]}
for p in P:
    q=p['p_risk_above']<=.05;s=p['p_saving_below']<=.05
    G['b' if q and s else 'q' if q else 's' if s else 'u'].append(p)
print({k:len(v) for k,v in G.items()})
a.axvspan(-2,2,ymin=0,color='none');a.fill_between([-3,2],20,100,color='#dfeee3',lw=0,zorder=0)
a.axvline(2,color='#555',lw=.6,ls='--');a.axhline(20,color='#555',lw=.6,ls='--')
for k,c,m,l in(('s','#2a6fbb','s','rejected on saving'),('q','#c8501e','^','rejected on quality'),('b','#7a4fa3','D','rejected on both'),('u','#111111','o','undecided')):
    if G[k]:a.scatter([100*p['delta_hat'] for p in G[k]],[100*p['saving'] for p in G[k]],s=13,marker=m,facecolor=c if k!='u' else 'white',edgecolor=c,lw=.8,label=f'{l} ({len(G[k])})',zorder=3)
b=[p for p in P if p['policy'].startswith('k2_tau0.75_cut1024')][0];x,y=100*b['delta_hat'],100*b['saving']
a.annotate('policy of the\nintroduction',(x,y),xytext=(2.6,52),fontsize=6.5,arrowprops=dict(arrowstyle='-',lw=.5))
a.text(-2.6,88,'claim holds',fontsize=6.5,color='#2c6b3f',va='top')
a.set_xlim(-3,None);a.set_ylim(None,100);a.set_xlabel('excess error over phi-4 (points, estimate)');a.set_ylabel('saving (%, estimate)')
for s in('top','right'):a.spines[s].set_visible(False)
a.legend(fontsize=6,frameon=False,loc='lower center',bbox_to_anchor=(.45,1.0),ncol=2,columnspacing=.8,handletextpad=.1,borderpad=0)
f.tight_layout(pad=.3);f.savefig('F8_report.pdf');f.savefig('F8.png',dpi=220)
json.dump({k:len(v) for k,v in G.items()},open('fig8_counts.json','w'))
