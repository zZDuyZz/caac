import numpy as np
from scipy.stats import norm, binom
from scipy.optimize import brentq
def asym(eps,q,delta,power):
    g=eps/2
    return (norm.ppf(1-delta)+norm.ppf(power))**2*q/g**2
def trinom_probs(n,a,b):
    # distribution of (k+,k-) ; enumerate via k_total ~ Bin(n,a+b), k+ | total ~ Bin(total, a/(a+b))
    pass
def np_power(n,eps,q,delta):
    # exact Neyman-Pearson (randomized) power at alt eps/2 vs simple null at eps
    a0=(q+eps)/2;b0=(q-eps)/2;g=eps/2;a1=(q+eps-g)/2;b1=(q-eps+g)/2
    ks=np.arange(n+1)
    # outcomes (kp,km), kp+km<=n
    from scipy.special import gammaln
    def lp(a,b):
        KP,KM=np.meshgrid(ks,ks,indexing='ij')
        m=KP+KM<=n
        z=n-KP-KM
        with np.errstate(all='ignore'):
            l=(gammaln(n+1)-gammaln(KP+1)-gammaln(KM+1)-gammaln(np.where(m,z,0)+1)
               +KP*np.log(a)+KM*np.log(b)+np.where(m,z,0)*np.log(1-a-b))
        return np.where(m,l,-np.inf)
    L0=lp(a0,b0);L1=lp(a1,b1)
    m=np.isfinite(L0)
    llr=(L1-L0)[m];p0=np.exp(L0[m]);p1=np.exp(L1[m])
    o=np.argsort(-llr);p0=p0[o];p1=p1[o]
    c0=np.cumsum(p0)
    i=np.searchsorted(c0,delta)   # first index where cum>delta
    pw=p1[:i].sum()
    # randomize boundary outcome
    rem=delta-(c0[i-1] if i>0 else 0)
    pw+=p1[i]*rem/p0[i]
    return pw
def n_exact(eps,q,delta,power,lo=20,hi=3000):
    f=lambda n:np_power(int(n),eps,q,delta)-power
    lo,hi=int(lo),int(hi)
    while lo<hi:
        mid=(lo+hi)//2
        if f(mid)>=0: hi=mid
        else: lo=mid+1
    return lo
if __name__=="__main__":
    pw=0.8**0.5
    print("power per leg",round(pw,3))
    for eps,audit1,audit50 in [(0.05,1600,4400),(0.10,400,1200)]:
        q=0.10 if eps<=0.05 else 0.25
        for K,aud in [(1,audit1),(50,audit50)]:
            d=0.10/K
            na=asym(eps,q,d,pw)
            print(f"eps={eps} q={q} K={K}: asymptotic {na:.0f}  audit(paper) {aud}  ratio {aud/na:.2f}")
    # exact check at eps=0.05,q=.1,K=1
    for eps,q,K in [(0.10,0.25,1),(0.05,0.10,1)]:
        ne=n_exact(eps,q,0.10/K,pw,20,2500)
        print("exact NP",eps,q,K,ne,"asym",round(asym(eps,q,0.1/K,pw)))
    for eps,q in [(0.02,0.10)]:
        for K in (1,50):
            print("eps .02 asym",K,round(asym(eps,q,0.1/K,pw)))
