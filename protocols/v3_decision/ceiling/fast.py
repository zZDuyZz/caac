import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,os.path.join(HERE,'lib')]
import math,numpy as np
from caac.pool_v1 import ceiling as C
def p_fast(A,B,D,*,eps,s,big_max):
    A=np.asarray(A,float);B=np.asarray(B,float);D=np.asarray(D,float);n=len(B);e=C._edges(n);logk=best=0.
    for a,b in zip(e[:-1],e[1:]):
        m=B[:a].mean();pick=None
        for u in C.MULTIPLIERS:
            k=u*m;w=np.minimum(B[:a],A[:a]+k*D[:a])-(1-s)*B[:a]-k*eps;mu=w.mean()
            if mu<=0: continue
            q=(w*w).mean();st=min(C.CAP/(k*(1+eps)+(1-s)*big_max),.7*mu/(q+1e-300));g=st*mu-.5*st*st*q
            if pick is None or g>pick[0]: pick=(g,k,st)
        if pick is None: continue
        _,k,st=pick;w=np.minimum(B[a:b],A[a:b]+k*D[a:b])-(1-s)*B[a:b]-k*eps
        c=logk+np.cumsum(np.log1p(st*w));best=max(best,c.max());logk=c[-1]
    return min(1.,math.exp(-best))
def perfect(A,B,D,eps):
    A=np.asarray(A,float);B=np.asarray(B,float);D=np.asarray(D,float);m=B.mean()
    f=lambda k:np.minimum(B,A+k*D).mean()-k*eps
    lo,hi=0.,1e4*m
    for _ in range(120):
        x,y=lo+(hi-lo)/3,hi-(hi-lo)/3
        if f(x)<f(y): lo=x
        else: hi=y
    return 1-max(f(0.),f((lo+hi)/2))/m
