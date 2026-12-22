"""P3 audit (exploratory): (1) recompute the scaled Jacobian condition number of every KR16-type reference vector in an independent implementation (Pinocchio),
(2) check it against the stored 'cond' column, (3) re-score the P3 rule (smallest condition number) under alternative orientation-row scalings L_C.
Scoring is the vector-level graph outcome of Section 4.3 (mean completed fraction of 8 paths, 5 deg step), baseline RANDOM_PRINCIPAL. Usage: python3 -I p3_scaling_audit.py"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__)); FIN=os.path.dirname(HERE); CONF=os.path.join(FIN,'confirmatory')
sys.path[:0]=[os.path.join(CONF,'source'),CONF,os.path.join(FIN,'plan6')]
import numpy as np,pandas as pd,pinocchio as pin
import rehab_reaching_study as m
os.chdir(HERE)
model=pin.buildModelFromUrdf(os.path.join(HERE,'kr16_type.urdf')); data=model.createData(); FID=model.getFrameId('tcp')
def Jp(q):
    pin.computeJointJacobians(model,data,q); pin.updateFramePlacements(model,data)
    J=pin.getFrameJacobian(model,data,FID,pin.ReferenceFrame.LOCAL_WORLD_ALIGNED).copy(); J[:3]*=1000.0; return J   # mm per rad rows 0-2, rad per rad rows 3-5
def cond(J,LC):
    A=J.copy(); A[3:]*=LC; sv=np.linalg.svd(A,compute_uv=False); return sv[0]/sv[-1],sv[-1]
V=pd.read_csv(os.path.join(CONF,'vector_results.csv')); qc=[f'q{j}_deg' for j in range(1,7)]
print('== (1,2) independent condition number, LC = 100 mm, all',len(V),'reference vectors')
Q=np.deg2rad(V[qc].values.astype(float)); c_pin=np.array([cond(Jp(q),100.0)[0] for q in Q]); c_own=V.cond.values
rel=np.abs(c_pin-c_own)/c_own; print(f'max relative difference vs stored cond: {rel.max():.2e}; median {np.median(rel):.2e}; vectors with cond > 1e3: {(c_own>1e3).sum()}; max cond {c_own.max():.1f}; min sigma_min stored {V.sigma_min.min():.4g}')
# analytic Jacobian vs finite difference, own model
worst=0
for q in Q[:300]:
    J=m.jacobian(q); N=np.zeros((6,6)); h=1e-7
    for j in range(6):
        d=q.copy(); d[j]+=h; T1=m.fk(d); T0=m.fk(q); N[:3,j]=(T1[:3,3]-T0[:3,3])/h
        Rd=T1[:3,:3]@T0[:3,:3].T; N[3:,j]=np.array([Rd[2,1]-Rd[1,2],Rd[0,2]-Rd[2,0],Rd[1,0]-Rd[0,1]])/2/h
    worst=max(worst,np.abs(J-N).max()/max(1,np.abs(J).max()))
print(f'own analytic Jacobian vs finite difference (300 vectors): worst relative error {worst:.1e}')
print('\n== (3) P3 under alternative scalings, 150 poses')
import plan4_loaders as L
g=pd.read_csv(os.path.join(CONF,'graph_results_long.csv')); ALL=L.ALL
key={}
poses=[]
Vi=V.set_index(['configuration']) 
for c,gg in g.groupby('configuration'):
    vv=V[V.configuration==c]; Qd=np.round(gg[qc].drop_duplicates().values,6)
    lookup={tuple(np.round(r[qc].values.astype(float),6)):(r.margin_deg,r.cond) for _,r in vv.iterrows()}
    ok=np.zeros((len(Qd),8)); idx={tuple(q):i for i,q in enumerate(Qd)}
    gq=gg.copy(); gq['k']=[tuple(np.round(r,6)) for r in gq[qc].values.astype(float)]
    for _,r in gq.iterrows(): ok[idx[r.k],ALL.index(r.path)]=r.ok_d5
    mg=np.array([lookup[tuple(q)][0] for q in Qd]); Qr=np.deg2rad(Qd)
    poses.append(dict(Q=Qr,ok=ok,margin=mg,pr=np.abs(Qr).max(axis=1)<=np.pi+1e-9))
rg=np.random.default_rng(3)
def ci(x): return np.percentile([x[rg.integers(0,len(x),len(x))].mean() for _ in range(5000)],[2.5,97.5])*100
def pval(x,n=100000):
    s=rg.choice([-1,1],size=(n,len(x))); return ((np.abs((s*x).mean(axis=1))>=abs(x.mean())-1e-15).sum()+1)/(n+1)
res={}
scal=[('translation only (LC=0, 3 rows)',None),('unscaled (LC=1)',1.0),('LC=10 mm',10.0),('LC=50 mm',50.0),('LC=100 mm (manuscript)',100.0),('LC=200 mm',200.0),('LC=500 mm',500.0),('LC=1000 mm',1000.0)]
for name,LC in scal:
    d3=[];d2=[]
    for P in poses:
        sc=P['ok'].mean(axis=1)
        if len(sc)<2 or not P['pr'].any(): continue
        if LC is None:
            cs=[]
            for q in P['Q']:
                sv=np.linalg.svd(Jp(q)[:3],compute_uv=False); cs.append(sv[0]/sv[-1])
            cs=np.array(cs)
        else: cs=np.array([cond(Jp(q),LC)[0] for q in P['Q']])
        i3=np.lexsort((-P['margin'],cs))[0]
        d3.append(sc[i3]-sc[P['pr']].mean()); d2.append(sc[P['margin'].argmax()]-sc[P['pr']].mean())
    d3=np.array(d3); l,h=ci(d3); print(f'{name:34s} P3 - RANDOM_PRINCIPAL {d3.mean()*100:+.2f} [{l:+.2f},{h:+.2f}] p={pval(d3):.4f}   (P2 - RP {np.mean(d2)*100:+.2f})')
