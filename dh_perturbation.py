"""A9-C (exploratory): robustness of the KR16-type start-rule ranking to the nominal DH parameters.
The same 150 joint configurations are re-posed in each perturbed model, all in-limit IK vectors are enumerated in closed form (fast_ik recalibrates itself),
and the graph reference (5 deg step, 101 waypoints) is run on the six task-style paths (forward, lateral, circular; cubic, quintic).
Rules as in Section 3.4 (RANDOM_PRINCIPAL, P2 margin, HOME, MH hybrid, ORACLE). Variants: nominal; a4 = 0; a3 +-3%; d4 +-3%; two random +-2% draws (seeds 1, 2) of a3, a4, d4, d6.
a2 and d1 are not perturbed because fast_ik fixes the shoulder point from them.
Usage: python3 -I dh_perturbation.py"""
import os,sys,importlib
HERE=os.path.dirname(os.path.abspath(__file__)); FIN=os.path.dirname(HERE); CONF=os.path.join(FIN,'confirmatory'); P6=os.path.join(FIN,'plan6')
sys.path[:0]=[os.path.join(CONF,'source'),CONF]
import numpy as np,pandas as pd
import rehab_reaching_study as m
import graph_search as GS
sys.path.insert(0,P6); import plan4_loaders as L
os.chdir(HERE)
import fast_ik as F
A0=m.A.copy(); D0=m.D.copy(); HOME=L.HOME['KR16']; DEG=np.pi/180
C=pd.read_csv(f'{CONF}/confirm_configs.csv'); qc=[f'q{j}_deg' for j in range(1,7)]
Sc={'cubic':lambda u:3*u**2-2*u**3,'quintic':lambda u:10*u**3-15*u**4+6*u**5}
def offs(p,sc):
    s=Sc[sc](np.linspace(0,1,101))
    if p=='forward': return np.stack([80*s,0*s,40*s],1)
    if p=='lateral': return np.stack([0*s,70*s,25*s],1)
    th=2*np.pi*s; return np.stack([-40+40*np.cos(th),40*np.sin(th),0*s],1)
COMBOS=[(p,c) for p in ('forward','lateral','circular') for c in ('cubic','quintic')]
def posesT(T0,p,sc):
    out=[]
    for o in offs(p,sc):
        T=T0.copy(); T[:3,3]=T0[:3,3]+o; out.append(T)
    return out
def variants():
    v={'nominal':(A0,D0)}
    a=A0.copy(); a[3]=0; v['a4 = 0']=(a,D0)
    for s in (+0.03,-0.03):
        a=A0.copy(); a[2]*=1+s; v[f'a3 {s:+.0%}']=(a,D0)
        d=D0.copy(); d[3]*=1+s; v[f'd4 {s:+.0%}']=(A0,d)
    for seed in (1,2):
        r=np.random.default_rng(seed); a=A0.copy(); d=D0.copy(); f=lambda: 1+r.uniform(-0.02,0.02)
        a[2]*=f(); a[3]*=f(); d[3]*=f(); d[5]*=f(); v[f'random +-2% (seed {seed})']=(a,d)
    return v
def run(name,a,d):
    m.A[:]=a; m.D[:]=d; importlib.reload(F); GS.F=F
    rows=[]; gen=0; n=0
    for i in range(len(C)):
        q0=np.deg2rad(C.iloc[i][qc].values.astype(float)); T0=m.fk(q0)
        res=[]
        for p,sc in COMBOS:
            layers=[np.array([np.degrees(s['q']) for s in F.enumerate_ik_fast(T)]).reshape(-1,6) for T in posesT(T0,p,sc)]
            res.append((layers[0],GS.good_sets(layers,5.0,[None])[None]))
        L0=res[0][0]; n+=1
        if len(L0)==0: continue
        gen+=int(np.any(np.abs(np.deg2rad(L0)-q0).max(axis=1)<1e-5))
        if len(L0)<2: continue
        Q=np.deg2rad(L0); mg=np.array([m.joint_limit_margin(q) for q in Q]); ok=np.stack([r[1] for r in res],1); pr=np.abs(Q).max(axis=1)<=np.pi+1e-9
        sc_=ok.mean(axis=1)
        if mg.max()<=0 or not pr.any(): continue
        dd=((Q-HOME)**2).sum(axis=1); keep=mg>=0.8*mg.max()
        rows.append(dict(RP=sc_[pr].mean(),P2=sc_[mg.argmax()],HOME=sc_[dd.argmin()],MH=sc_[np.where(keep,dd,np.inf).argmin()],ORACLE=sc_.max(),nv=len(L0)))
    df=pd.DataFrame(rows); print(f'\n== {name}: poses used {len(df)} of {n}; original start vector recovered in {gen}; mean vectors per pose {df.nv.mean():.1f}',flush=True)
    rg=np.random.default_rng(5)
    def ci(x): return np.percentile([x[rg.integers(0,len(x),len(x))].mean() for _ in range(4000)],[2.5,97.5])*100
    out={}
    for a_,b_ in (('MH','RP'),('P2','RP'),('HOME','RP'),('MH','HOME'),('MH','P2')):
        x=(df[a_]-df[b_]).values; lo,hi=ci(x); out[f'{a_}-{b_}']=(x.mean()*100,lo,hi); print(f'  {a_}-{b_}: {x.mean()*100:+.2f} [{lo:+.2f},{hi:+.2f}]',flush=True)
    rec=(df.MH.mean()-df.RP.mean())/(df.ORACLE.mean()-df.RP.mean()); print(f'  share of oracle gain recovered by MH: {rec*100:.0f}%; oracle-RP {(df.ORACLE.mean()-df.RP.mean())*100:.1f} points')
    return out
if __name__=='__main__':
    for name,(a,d) in variants().items(): run(name,a,d)
    m.A[:]=A0; m.D[:]=D0
