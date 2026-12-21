import numpy as np,json
from scipy.special import gammaln
PW=0.8**0.5
def np_power(n,eps,m,q,delta,W=9):
    a0=(q+eps)/2;b0=(q-eps)/2;a1=(q+m)/2;b1=(q-m)/2
    def rng_(a):
        mu=n*a;s=(n*a*(1-a))**.5
        return max(0,int(mu-W*s)),min(n,int(mu+W*s)+1)
    kl=min(rng_(a0)[0],rng_(a1)[0]);kh=max(rng_(a0)[1],rng_(a1)[1])
    ml=min(rng_(b0)[0],rng_(b1)[0]);mh=max(rng_(b0)[1],rng_(b1)[1])
    KP,KM=np.meshgrid(np.arange(kl,kh+1),np.arange(ml,mh+1),indexing='ij')
    z=n-KP-KM;ok=z>=0;z=np.where(ok,z,0)
    base=gammaln(n+1)-gammaln(KP+1)-gammaln(KM+1)-gammaln(z+1)
    L0=(base+KP*np.log(a0)+KM*np.log(b0)+z*np.log(1-a0-b0))[ok]
    L1=(base+KP*np.log(a1)+KM*np.log(b1)+z*np.log(1-a1-b1))[ok]
    o=np.argsort(-(L1-L0));p0=np.exp(L0)[o];p1=np.exp(L1)[o]
    c=np.cumsum(p0);i=int(np.searchsorted(c,delta))
    return p1[:i].sum()+p1[i]*(delta-(c[i-1] if i else 0))/p0[i]
def n_exact(eps,m,q,delta,lo=100,hi=400000):
    while lo<hi:
        mid=(lo+hi)//2
        if np_power(mid,eps,m,q,delta)>=PW: hi=mid
        else: lo=mid+1
    return lo
D=json.load(open('gsm_D.json'));q=D['q'];m=D['meanD'];eps=0.02
out={'q':q,'m':m}
for name,dl in (('single',0.10),('bonf50',0.10/50)):
    out[name]=n_exact(eps,m,q,dl)
    print(name,out[name],flush=True)
json.dump(out,open('gsm_np.json','w'))
