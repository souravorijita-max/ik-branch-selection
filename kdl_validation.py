"""A9-B (exploratory): independent IK cross-validation with Orocos KDL (the default MoveIt solver family), WITHOUT MoveIt.
KDL chain built from the same modified-DH parameters as kr16_type.urdf. IK = ChainIkSolverPos_NR_JL (Newton-Raphson with joint limits, as in MoveIt's KDL plugin) seeded from the previous state.
Tests: (1) FK vs the original model on 2000 random configurations; (2) IK on the 150 PLAN2 poses from two seeds; (3) the six task-style paths tracked from all 10 start vectors with
sequential seeded IK (as in MoveIt's Cartesian-path service), success = in limits, 0.1 mm per axis, 1e-3 rad, joint step <= 10 deg.
Needs Orocos KDL with Python bindings (PyKDL) built from source (see ../README.md). Set KDL_LIB_DIR to the folder holding PyKDL*.so and liborocos-kdl.so (default /tmp/kdlinst/lib) and LD_LIBRARY_PATH to the same folder.
Usage: KDL_LIB_DIR=/path/to/lib LD_LIBRARY_PATH=/path/to/lib python3 -I kdl_validation.py"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__)); FIN=os.path.dirname(HERE); CONF=os.path.join(FIN,'confirmatory')
sys.path[:0]=[os.environ.get('KDL_LIB_DIR','/tmp/kdlinst/lib'),os.path.join(CONF,'source'),CONF]
import numpy as np,pandas as pd,PyKDL as K
import rehab_reaching_study as m, fast_ik as FI
os.chdir(HERE)
A,AL,D,OFF,LO,HI=m.A,m.ALPHA,m.D,m.OFFSET,m.LOWER,m.UPPER
def fr(R,p): return K.Frame(K.Rotation(*R.flatten()),K.Vector(*p))
def RX(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def RZ(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
ch=K.Chain()
for i in range(6):
    ch.addSegment(K.Segment(K.Joint(K.Joint.Fixed),fr(RX(AL[i]),[A[i]/1000,0,0])))
    ch.addSegment(K.Segment(K.Joint(K.Joint.RotZ),fr(RZ(OFF[i]),[0,0,D[i]/1000])))
lo,hi=K.JntArray(6),K.JntArray(6)
for i in range(6): lo[i]=LO[i]; hi[i]=HI[i]
fk=K.ChainFkSolverPos_recursive(ch); vel=K.ChainIkSolverVel_pinv(ch)
ik=K.ChainIkSolverPos_NR_JL(ch,lo,hi,fk,vel,500,1e-6)
def ja(q):
    a=K.JntArray(6)
    for i in range(6): a[i]=float(q[i])
    return a
def kfk(q):
    f=K.Frame(); fk.JntToCart(ja(q),f); T=np.eye(4)
    T[:3,:3]=[[f.M[r,c] for c in range(3)] for r in range(3)]; T[:3,3]=[f.p[i]*1000 for i in range(3)]; return T
def kik(T,seed):
    f=K.Frame(K.Rotation(*T[:3,:3].flatten()),K.Vector(*(T[:3,3]/1000))); out=K.JntArray(6); r=ik.CartToJnt(ja(seed),f,out)
    return (r>=0),np.array([out[i] for i in range(6)])
def rerr(Ra,Rb): c=np.clip((np.trace(Ra@Rb.T)-1)/2,-1,1); return float(np.arccos(c))
rng=np.random.default_rng(20261221); Q=rng.uniform(LO,HI,(2000,6)); ep=[];eo=[]
for q in Q:
    a,b=m.fk(q),kfk(q); ep.append(np.linalg.norm(a[:3,3]-b[:3,3])); eo.append(rerr(a[:3,:3],b[:3,:3]))
print('== K1 FK, KDL chain vs original model, 2000 random in-limit configurations')
print(f'position max {max(ep):.3e} mm; orientation max {max(eo):.3e} rad')
C=pd.read_csv(f'{CONF}/confirm_configs.csv'); qc=[f'q{j}_deg' for j in range(1,7)]
print('\n== K2 IK on the 150 PLAN2 poses (NR_JL, 500 iterations, eps 1e-6); success = converged AND within limits')
rs=np.random.default_rng(7)
for seedname in ('zero','start','random x3'):
    ok=0;rec=[];inl=0
    for _,r in C.iterrows():
        qs=np.deg2rad(r[qc].values.astype(float)); T=m.fk(qs); got=False
        seeds={'zero':[np.zeros(6)],'start':[qs],'random x3':[rs.uniform(LO,HI) for _ in range(3)]}[seedname]
        for sd in seeds:
            s,q=kik(T,sd)
            if s:
                got=True; Tc=m.fk(q); rec.append((np.linalg.norm(Tc[:3,3]-T[:3,3]),rerr(Tc[:3,:3],T[:3,:3]))); inl+=int(((q>=LO-1e-9)&(q<=HI+1e-9)).all()); break
        ok+=got
    rc=np.array(rec)
    print(f'seed {seedname:10s}: success {ok}/150; reconstruction max {rc[:,0].max():.2e} mm, {rc[:,1].max():.2e} rad; within limits {inl}/{ok}')
print('\n== K3 task-style paths, sequential seeded IK, from every start vector at [0,-80,80,0,45,0]')
q0=np.deg2rad([0,-80,80,0,45,0]); T0=m.fk(q0); starts=np.array([s['q'] for s in FI.enumerate_ik_fast(T0)])
S={'cubic':lambda u:3*u**2-2*u**3,'quintic':lambda u:10*u**3-15*u**4+6*u**5}
def offs(p,sc):
    s=S[sc](np.linspace(0,1,101))
    if p=='forward': return np.stack([80*s,0*s,40*s],1)
    if p=='lateral': return np.stack([0*s,70*s,25*s],1)
    th=2*np.pi*s; return np.stack([-40+40*np.cos(th),40*np.sin(th),0*s],1)
rows=[]
for p in ('forward','lateral','circular'):
    for sc in ('cubic','quintic'):
        Ts=[]
        for o in offs(p,sc): T=T0.copy(); T[:3,3]+=o; Ts.append(T)
        n_ok=0; fails={'ik':0,'jump':0}; maxstep=0
        for qs in starts:
            q=qs.copy(); good=True; ms=0
            for T in Ts[1:]:
                s,qn=kik(T,q)
                if not s: good=False; fails['ik']+=1; break
                st=np.degrees(np.abs(qn-q).max()); ms=max(ms,st)
                Tc=m.fk(qn)
                if st>10: good=False; fails['jump']+=1; break
                if (np.abs(Tc[:3,3]-T[:3,3]).max()>=0.1) or rerr(Tc[:3,:3],T[:3,:3])>=1e-3: good=False; fails['ik']+=1; break
                q=qn
            n_ok+=good; maxstep=max(maxstep,ms)
        print(f'{p:9s}{sc:8s} KDL success {n_ok}/{len(starts)}  (failures: IK/accuracy {fails["ik"]}, jump {fails["jump"]}); max joint step {maxstep:.2f} deg')
