import numpy as np
from scipy.stats import binom, norm
from scipy.special import gammaln
PW=0.8**0.5
def np_power(n,eps,q,delta,W=9):
    g=eps/2
    a0=(q+eps)/2;b0=(q-eps)/2;a1=(q+eps-g)/2;b1=(q-eps+g)/2
    def rng_(a):
        m=n*a;s=(n*a*(1-a))**.5
        return max(0,int(m-W*s)),min(n,int(m+W*s)+1)
    kl,kh=rng_(max(a0,a1)); ml,mh=rng_(max(b0,b1))
    kl=min(kl,rng_(min(a0,a1))[0]); ml=min(ml,rng_(min(b0,b1))[0])
    KP,KM=np.meshgrid(np.arange(kl,kh+1),np.arange(ml,mh+1),indexing='ij')
    z=n-KP-KM
    ok=z>=0; z=np.where(ok,z,0)
    base=gammaln(n+1)-gammaln(KP+1)-gammaln(KM+1)-gammaln(z+1)
    L0=base+KP*np.log(a0)+KM*np.log(b0)+z*np.log(1-a0-b0)
    L1=base+KP*np.log(a1)+KM*np.log(b1)+z*np.log(1-a1-b1)
    L0=L0[ok];L1=L1[ok]
    llr=L1-L0;o=np.argsort(-llr)
    p0=np.exp(L0)[o];p1=np.exp(L1)[o]
    c=np.cumsum(p0);i=int(np.searchsorted(c,delta))
    return p1[:i].sum()+p1[i]*(delta-(c[i-1] if i else 0))/p0[i]
def n_exact(eps,q,delta,lo,hi):
    while lo<hi:
        m=(lo+hi)//2
        if np_power(m,eps,q,delta)>=PW: hi=m
        else: lo=m+1
    return lo
for eps,q in [(0.05,0.10),(0.02,0.10)]:
    print(eps,q,n_exact(eps,q,0.10,200,12000))
