"""All data figures of the paper, one style. Usage: python support/figures/figs.py OUT_DIR (needs numpy, matplotlib and the font Liberation Serif). Figure 1 (support/figures/F1_pipeline.pdf) is a drawing, not a data figure; Figure 9 is drawn by protocols/v3_decision/ceiling/fig_frontier.py."""
import json,sys,glob
from math import sqrt
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,NullLocator,FuncFormatter
from pathlib import Path
import gzip
ROOT=Path(__file__).resolve().parents[2];V=ROOT/'protocols/v3_decision'
SEL=ROOT/'support/sel_sim_result.json';NEED=V/'a2_need_sim/need_final.json';M4=V/'m4/results/m4_runs_v313.jsonl.gz'
L6=V/'lock6_analysis/lock6_summary.json';REP=V/'checks_1222/phi_h1_gsm8k_lambda3.9_report.json'
OUT=sys.argv[1].rstrip('/')+'/'
OURS,ORANGE,GREEN,RED,PURPLE,GREY='#0072B2','#D98200','#1B7F4B','#B5402A','#7A4FA3','#6E6E6E'
plt.rcParams.update({'font.family':'Liberation Serif','mathtext.fontset':'stix','font.size':8,'axes.labelsize':8,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'legend.fontsize':7.5,
 'pdf.fonttype':42,'axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'legend.frameon':False,'xtick.major.size':2.5,'ytick.major.size':2.5})
W=3.03
def fig(h,w=W,**k):return plt.subplots(figsize=(w,h),layout='constrained',**k)
def save(f,n):f.savefig(OUT+n+'.pdf');plt.close(f)
# --- selection
R=json.load(open(SEL))['results'];n=[128,250,500,1000];f,a=fig(1.6)
for k,c,m,ls,l in(('point',GREY,'s','--','best point estimate'),('interval',ORANGE,'^','-.','normal interval per policy'),('audit',OURS,'o','-','CAAC-Audit')):
    a.plot(range(4),[100*R[str(x)][k] for x in n],color=c,marker=m,ls=ls,lw=1.3,ms=4,label=l,clip_on=False,zorder=3)
a.axhline(10,color='#222',lw=.6,ls=':');a.text(3.05,12,r'$\delta=10\%$',ha='right',va='bottom',fontsize=7.5)
a.set_xticks(range(4),['128','250','500','1,000']);a.set_xlim(-.1,3.1);a.set_ylim(0,100);a.set_yticks([0,25,50,75,100]);a.set_xlabel('questions $n$');a.set_ylabel('wrong GO (% of runs)')
a.legend(loc='upper right',borderpad=0,handlelength=2.6);save(f,'F4_selection')
# --- registered cascade: policies in the plane
d=json.load(open(L6))['main']['policies'];f,a=fig(2.0)
a.axvspan(-.6,2,ymin=0,color='#E6F1EA',lw=0,zorder=0);a.axvline(2,color='#222',lw=.6,ls=':')
P=[('k1_tau1_cutnone_escalate','Gemini Flash alone','rejected',RED,'X'),('k3_tau0.5_cutnone_escalate','2 of 3 agree','rejected',RED,'X'),('k2_tau0.75_cutnone_escalate','2 agree','undecided',ORANGE,'D'),('k3_tau0.75_cutnone_escalate','3 agree','GO',GREEN,'o')]
XY={}
for k,l,v,c,m in P:
    x,y=d[k]['excess_pts'],100*d[k]['saving'];XY[l]=(x,y);a.scatter([x],[y],s=38,marker=m,color=c,zorder=4,lw=0)
kw=dict(fontsize=7.5,va='center',linespacing=1.05)
a.text(9.1,99,'Gemini Flash alone:\nrejected',ha='right',color=RED,**kw)
a.text(3.95,74.8,'two of three agree: rejected',ha='left',color=RED,**kw)
a.text(2.25,54.1,'two agree: undecided\n(chosen by the point estimate)',ha='left',color='#9A5B00',**kw)
a.text(2.25,34,'all three agree: GO\n(at least 40% certified)',ha='left',color=GREEN,**kw)
a.annotate('',xy=(.75,41),xytext=(2.2,35.5),arrowprops=dict(arrowstyle='-',lw=.6,color=GREEN))
a.text(1.9,109,r'within $\varepsilon$',ha='right',va='center',fontsize=7.5,color='#3c6b4f')
a.axhline(20,color='#222',lw=.6,ls=':');a.text(10.2,21,r'$s=20\%$',ha='right',va='bottom',fontsize=7.5)
a.set_xlim(-.6,10.3);a.set_ylim(10,115);a.set_yticks([20,40,60,80,100]);a.set_xticks([0,2,4,6,8,10]);a.set_xlabel('excess error over GPT-4o (points)');a.set_ylabel('saving (%)');save(f,'F2_cascade')
# --- sample size
R=json.load(open(NEED));f,a=fig(1.9)
for K,ls,m,c in((200,':','D',PURPLE),(50,'-.','^',ORANGE),(10,'--','s',GREY),(1,'-','o',OURS)):
    q=sorted((r['eps'],r['n']) for r in R if r['K']==K and r['theta']==.10);a.plot(*zip(*q),ls=ls,marker=m,color=c,lw=1.2,ms=3.6,label=f'{K} '+('policy' if K==1 else 'policies'))
a.set_xscale('log');a.set_yscale('log');a.axhline(1319,color='#222',lw=.6,ls=':');a.text(.0193,1130,'GSM8K test set: 1,319',fontsize=7.5,va='top')
a.xaxis.set_major_locator(FixedLocator([.02,.03,.05,.10]));a.xaxis.set_minor_locator(NullLocator());a.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{100*x:.0f}'))
a.yaxis.set_major_locator(FixedLocator([500,1000,2000,5000,10000,20000]));a.yaxis.set_minor_locator(NullLocator());a.yaxis.set_major_formatter(FuncFormatter(lambda y,_:f'{int(y):,}'))
a.set_xlim(.0185,.108);a.set_ylim(350,32000);a.set_xlabel(r'tolerance $\varepsilon$ (points)');a.set_ylabel('questions needed');a.legend(loc='upper right',borderpad=0,handlelength=2.6);save(f,'F5_sens')
# --- worked example
rep=json.load(open(REP))
def rows(o):
    if isinstance(o,list) and o and isinstance(o[0],dict) and 'p_risk_go' in o[0]:return o
    for v in(o.values() if isinstance(o,dict) else o if isinstance(o,list) else []):
        r=rows(v)
        if r:return r
Q=rows(rep);G={'s':[],'q':[],'b':[],'u':[]}
for p in Q:
    q=p['p_risk_above']<=.05;s=p['p_saving_below']<=.05;G['b' if q and s else 'q' if q else 's' if s else 'u'].append(p)
print({k:len(v) for k,v in G.items()});f,a=fig(2.5)
a.fill_between([-2,2],20,100,color='#E6F1EA',lw=0,zorder=0);a.axvline(2,color='#222',lw=.6,ls=':');a.axhline(20,color='#222',lw=.6,ls=':')
for k,c,m,l in(('s',OURS,'s','rejected on saving'),('q',RED,'^','rejected on quality'),('b',PURPLE,'D','rejected on both'),('u','#111','o','undecided')):
    a.scatter([100*p['delta_hat'] for p in G[k]],[100*p['saving'] for p in G[k]],s=20,marker=m,facecolor=matplotlib.colors.to_rgba(c,.35),edgecolor=c,lw=.7,label=f'{l} ({len(G[k])})',zorder=3)
b=[p for p in Q if p['policy'].startswith('k2_tau0.75_cut1024')][0]
a.annotate('policy of the\nintroduction',(100*b['delta_hat']+.12,100*b['saving']+1),xytext=(2.5,55),fontsize=7.5,arrowprops=dict(arrowstyle='-',lw=.6))
a.text(-1.85,95,'claim holds',fontsize=7.5,color='#3c6b4f',va='top');a.set_xlim(-2,8);a.set_ylim(-150,100);a.set_yticks([-150,-100,-50,0,50,100]);a.set_xlabel('excess error over phi-4 (points)');a.set_ylabel('saving (%)')
a.legend(loc='lower center',bbox_to_anchor=(.46,1.0),ncol=2,columnspacing=1,handletextpad=.2,borderpad=0);save(f,'F8_report')
# --- evidence gap
reach=[];ext=[]
for l in gzip.open(M4,'rt'):
    for x in json.loads(l)['runs']:
        if x['sub']['type']=='reachable':
            q=x['sub']['questions_needed'];reach.append(q)
            if x['follow']['kind']=='extension':ext.append((q,x['follow']['verdict']=='GO'))
q=np.array(reach,float);edges=[0,500,1000,2000,5000,1e9];lab=['up to\n500','500 to\n1,000','1,000 to\n2,000','2,000 to\n5,000','over\n5,000']
def wil(k,n,z=1.96):
    p=k/n;d_=1+z*z/n;c=(p+z*z/(2*n))/d_;h=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/d_;return c-h,c+h
B=[(sum(g for u,g in ext if lo<u<=hi),sum(1 for u,g in ext if lo<u<=hi)) for lo,hi in zip(edges,edges[1:])];print(len(q),len(ext),B)
f,ax=plt.subplots(1,2,figsize=(6.3,2.1),layout='constrained');a=ax[0]
be=np.array([250,500,1000,2000,5000,10000,20000,1e12]);c=[int(((q>lo)&(q<=hi)).sum()) for lo,hi in zip(be,be[1:])];print('hist',c,sum(c),(q<=250).sum())
nm=['250 to\n500','500 to\n1,000','1,000 to\n2,000','2,000 to\n5,000','5,000 to\n10,000','10,000 to\n20,000','over\n20,000']
a.bar(range(7),c,color=OURS,width=.72)
for i,v in enumerate(c):a.text(i,v+12,f'{v:,}',ha='center',va='bottom',fontsize=7.5)
a.set_xticks(range(7),nm,fontsize=6.6);a.set_ylabel('INCONCLUSIVE audits');a.set_xlabel('(a) questions the report asks for');a.set_ylim(0,max(c)*1.14)
a=ax[1]
for i,(k,m) in enumerate(B):
    lo,hi=wil(k,m);a.errorbar(i,100*k/m,yerr=[[100*(k/m-lo)],[100*(hi-k/m)]],fmt='o',color=OURS,ms=4.5,capsize=2.5,lw=1.1);a.text(i,104,f'{k} of {m}',ha='center',va='bottom',fontsize=7.5)
a.axhline(80,color="#222",lw=.6,ls=":")
a.set_xticks(range(5),lab,fontsize=6.6);a.set_xlim(-.5,4.5);a.set_ylim(0,113);a.set_yticks([0,20,40,60,80,100]);a.set_ylabel('reached GO (%)');a.set_xlabel('(b) questions asked for, then collected');save(f,'F7_need')
