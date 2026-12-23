import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,HERE]
import sys,json,gzip,math,time
from pathlib import Path
from collections import defaultdict
import numpy as np
R=REPO
from caac.pool_v1.audit import _order
from caac.pool_v1.lock import load_lock
from caac.pool_v1.crossmap import measures_for
from caac.pool_v1.crossmap import load_pool_v1
POOLS=Path(os.environ.get('CAAC_POOLS',os.path.join(WORK,'allpools')))
LOCK=[p for p in (Path(R)/'protocols').rglob('*lock*v3*.json') if 'confirm' not in str(p) and 'lock5' not in str(p) and 'lock6' not in str(p)]
KAP=np.array([0,.25,.5,1,2,4,8,16,32,64.])
def uni_p(A,B,D,Bcap,eps,s,level=.10,cap=.9):
    """p-value against 'some router meets the claim'. Multiplier and stake chosen from past rows only."""
    n=len(B);edges=sorted({0,*[int(x) for x in np.geomspace(20,max(21,n),16)],n}); edges=[e for e in edges if e<=n]
    logk=best=0.;c=2*math.log(1/level)
    for a,b in zip(edges[:-1],edges[1:]):
        if a==0: continue
        m=B[:a].mean();best_=None
        for k in KAP*m:
            W=np.minimum(B[:a],A[:a]+k*D[:a])-(1-s)*B[:a]-k*eps
            mu=W.mean();v=W.var()+1e-12
            if mu<=0: continue
            lo=-(k*(1+eps)+(1-s)*Bcap)
            l=min(cap/-lo,mu/(v+mu*mu)*.7) ; g=l*mu-.5*l*l*(v+mu*mu)
            if best_ is None or g>best_[0]: best_=(g,k,l)
        if best_ is None: continue
        _,k,l=best_
        W=np.minimum(B[a:b],A[a:b]+k*D[a:b])-(1-s)*B[a:b]-k*eps
        cs=logk+np.cumsum(np.log1p(l*W));best=max(best,cs.max());logk=cs[-1]
    return min(1.,math.exp(-best))
def ceiling(A,B,D,eps):
    """largest saving an oracle router could reach at excess <= eps (point estimate, by the dual)"""
    m=B.mean();return 1-max(np.mean(np.minimum(B,A+k*D)-k*eps) for k in np.r_[0,np.geomspace(.01,300,200)]*m)/m
if __name__=='__main__':
    print(LOCK)
