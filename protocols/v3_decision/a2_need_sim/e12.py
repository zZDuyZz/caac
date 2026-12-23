import ctypes as C,numpy as np,json,sys,math,random
sys.path.insert(0,'/path/to/work/gh/caac/src')
from caac.pool_v1.audit import _betting_fixed_n_p
L=C.CDLL('./bet.so');dp=np.ctypeslib.ndpointer(float)
L.bet.argtypes=[dp,C.c_int,C.c_double,C.c_double,C.c_double];L.bet.restype=C.c_double
L.power.argtypes=[C.c_int]+[C.c_double]*4+[C.c_int];L.power.restype=C.c_double
L.e2.argtypes=[C.c_int,C.c_int,C.c_double,C.c_double,dp,C.c_double,C.c_int,dp];L.seed.argtypes=[C.c_uint64]
rng=np.random.default_rng(0);mx=0
for _ in range(60):
    n=int(rng.integers(50,3000));x=rng.choice([.02-1,.02,1.02],size=n,p=[.06,.89,.05]);mx=max(mx,abs(min(1,math.exp(-L.bet(x,n,-.98,1.02,.002)))-_betting_fixed_n_p(x.tolist(),-.98,1.02,.002,None)))
print('C vs audit.py max diff',mx);assert mx<1e-9
L.seed(20261222);PW=.8**.5;out={'check':mx,'E1':[],'E2':[]}
for eps in(.02,.05,.10):
    for th in(.05,.10,.20,.40):
        if th<=eps/2:continue
        for K in(1,50):
            lv=.10/K;hi=200
            while L.power(hi,eps,th,eps/2,lv,2000)<PW:hi*=2
            lo=hi//2
            while hi-lo>max(4,.02*lo):
                m=(lo+hi)//2
                if L.power(m,eps,th,eps/2,lv,2000)>=PW:hi=m
                else:lo=m
            out['E1'].append(dict(eps=eps,theta=th,K=K,n=hi));print(out['E1'][-1],flush=True)
W={'near':[.01]+[.03]*49,'far':[.01]+[.05]*49,'all':[.01]*50}
for w,d in W.items():
    for n in(2000,5000,10000,15000,20000,25000,30000,40000):
        o=np.zeros(6);L.e2(n,50,.02,.10,np.array(d,float),.10,1000,o)
        out['E2'].append(dict(world=w,n=n,reps=1000,whole=o[0],whole_w=o[1],margin=o[2],margin_w=o[3],cheap=o[4],cheap_w=o[5]));print(out['E2'][-1],flush=True)
        json.dump(out,open('e12.json','w'),indent=1)
