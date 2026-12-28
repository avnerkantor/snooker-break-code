"""precision_run.py [PROCS] -- the runs behind Figs. 2, 3(b) and the coarse part of Fig. 4 (results/precision/, one file per chunk; resumable).
Takes hours. curve_<stroke>  3000 breaks: outcomes for 4 random aim shifts within +-eps at eps = 1e-2 ... 1e-12, and the distance between
             final positions for aim shifts of 1e-13, 1e-12, 1e-10, 1e-8 rad (front5 is the front stroke at 5 m/s)
bits         the 300 breaks of Section IV D: 200 aim replays at 1e-2 ... 1e-6
dt_<step>    the 3000 front20 breaks of curve_front20: the same 1e-12 shifts at contact steps 2e-7 and 1e-7 s"""
import os,sys,time,math,numpy as np
from multiprocessing import Pool
os.environ["REALSIM_PSET"]="sourced"; os.environ.pop("REALSIM_EC",None)
import realsim as RS,core_run as CR
from numba import njit
D="results/precision/"; CH=25; NB=3000; EPS=10.0**-np.arange(2,13.); DEL=np.array([1e-13,1e-12,1e-10,1e-8]); NR=4
CF=dict(CR.CFGS); CF["front5"]=list(CR.CFGS["front14"]); CF["front5"][4]=5.0; SEED={"front20":7120,"front9":7109,"side14":7114,"front14":7014,"front5":7105}
@njit
def z_info(seed): np.random.seed(seed); return np.random.randn(36)
def draws(c,b):   # break b of stroke c: its own stream, so chunks do not depend on each other
    r=np.random.default_rng([SEED[c],b]); return r.standard_normal(36),r.uniform(-1,1,(len(EPS),NR))
def final(z,x,P,G,cfg):
    S=np.zeros((22,13));pot=np.zeros(22,np.int64);st=np.zeros(4);sh=np.zeros(6);sh[2]=x;CR.setup(z,sh,S,P,cfg);RS.simulate(S,P,*G,200000,pot,st); return S[:,:2].copy(),(-1 if st[1]<0 else sum(1<<i for i in range(22) if pot[i]>0))
def job(j):
    kind,c,a=j; f=f"{D}{kind}_{c}_{a:05d}.npz"
    if os.path.exists(f): return
    P=CR.make_P();G=RS.snooker_table();R={}
    if kind=="curve":
        cfg=np.array(CF[c]);B=np.zeros(CH,np.int64);O=np.zeros((CH,len(EPS),NR),np.int64);X=np.zeros((CH,len(DEL)))
        for i in range(CH):
            z,u=draws(c,a+i);S0,B[i]=final(z,0.,P,G,cfg)
            for k,d in enumerate(DEL): X[i,k]=np.sqrt(((final(z,d,P,G,cfg)[0]-S0)**2).sum())
            for e in range(len(EPS)):
                for r in range(NR): O[i,e,r]=CR.run_plain(z,np.array([0,0,EPS[e]*u[e,r],0,0,0.]),P,*G,cfg)
        R=dict(B=B,O=O,X=X,EPS=EPS,DEL=DEL)
    elif kind=="dt":
        cfg=np.array(CF["front20"]);P[14]=float(c);B=np.zeros(CH,np.int64);O=np.zeros((CH,NR),np.int64)
        for i in range(CH):
            z,u=draws("front20",a+i);B[i]=CR.run_plain(z,np.zeros(6),P,*G,cfg)
            for r in range(NR): O[i,r]=CR.run_plain(z,np.array([0,0,1e-12*u[10,r],0,0,0.]),P,*G,cfg)
        R=dict(B=B,O=O)
    else:                                                    # bits: a = 5 x (seed-1)*100 + break index in steps of 5
        s,i0=a//100+1,a%100;cfg=np.array(CF["front14"]);B=np.zeros(5,np.int64);O=np.zeros((5,5,200),np.int64)
        for i in range(5):
            z=z_info(s*100000+i0+i);B[i]=CR.run_plain(z,np.zeros(6),P,*G,cfg);r=np.random.default_rng([7300,a+i])
            for e in range(5):
                for k in range(200): O[i,e,k]=CR.run_plain(z,np.array([0,0,EPS[e]*r.uniform(-1,1),0,0,0.]),P,*G,cfg)
        R=dict(B=B,O=O)
    np.savez_compressed(f[:-4]+".tmp.npz",**R);os.replace(f[:-4]+".tmp.npz",f)
def jobs():
    A=range(0,NB,CH);J=[("curve",c,a) for c in("front20","front9","side14") for a in A]+[("bits","front14",a) for a in range(0,300,5)]+[("dt",c,a) for c in("2e-7","1e-7") for a in A]+[("curve",c,a) for c in("front14","front5") for a in A]
    return J
if __name__=="__main__":
    os.makedirs(D,exist_ok=True); J=[j for j in jobs() if not os.path.exists(f"{D}{j[0]}_{j[1]}_{j[2]:05d}.npz")]; t=time.time(); print(time.strftime("%H:%M:%S"),len(J),"chunks to do",flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv)>1 else 6) as p:
        for n,_ in enumerate(p.imap_unordered(job,J,chunksize=1),1):
            if n%20==0: print(time.strftime("%H:%M:%S"),n,"/",len(J),J[min(n,len(J)-1)][:2],flush=True)
    print("finished, missing:",sum(not os.path.exists(f"{D}{j[0]}_{j[1]}_{j[2]:05d}.npz") for j in jobs()),flush=True)
