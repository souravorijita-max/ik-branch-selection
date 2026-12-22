"""A9-A: independent kinematic and trajectory cross-validation of the G19 KR16-type model.
Original implementation: modified-DH forward kinematics (rehab_reaching_study.py) with a numpy DLS tracker.
Independent implementation: the same robot written as a URDF (kr16_type.urdf) and evaluated with Pinocchio (rigid-body library); tracker uses Pinocchio frame Jacobians.
This is NOT MoveIt and NOT a physical-robot test. kr16_type.urdf and kr16_type.srdf are also provided for a MoveIt run by the reader.
Usage: python3 -I a9_validation.py"""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__)); FIN=os.path.dirname(HERE); CONF=os.path.join(FIN,'confirmatory')
sys.path[:0]=[os.path.join(CONF,'source'),CONF,HERE]
import numpy as np, pinocchio as pin
import rehab_reaching_study as m
import fast_ik as FI
os.chdir(HERE)
A,AL,D,OFF,LO,HI=m.A,m.ALPHA,m.D,m.OFFSET,m.LOWER,m.UPPER
def rpy(r,p,y): return f'{r:.15g} {p:.15g} {y:.15g}'
def write_urdf(path):
    s=['<?xml version="1.0"?>','<robot name="kr16_type">','  <link name="base_link"/>']
    prev='base_link'
    for i in range(6):
        s+=[f'  <link name="frame{i+1}"/>',f'  <link name="link{i+1}"/>',
        f'  <joint name="a{i+1}_fixed_pre" type="fixed"><parent link="{prev}"/><child link="frame{i+1}"/><origin xyz="{A[i]/1000:.15g} 0 0" rpy="{rpy(AL[i],0,0)}"/></joint>',
        f'  <joint name="joint_{i+1}" type="revolute"><parent link="frame{i+1}"/><child link="link{i+1}"/><origin xyz="0 0 0" rpy="0 0 0"/><axis xyz="0 0 1"/><limit lower="{LO[i]:.15g}" upper="{HI[i]:.15g}" effort="1000" velocity="6.28"/></joint>']
        nxt='tcp' if i==5 else f'post{i+1}'
        s+=[f'  <link name="{nxt}"/>',f'  <joint name="a{i+1}_fixed_post" type="fixed"><parent link="link{i+1}"/><child link="{nxt}"/><origin xyz="0 0 {D[i]/1000:.15g}" rpy="{rpy(0,0,OFF[i])}"/></joint>']
        prev=nxt
    s.append('</robot>'); open(path,'w').write('\n'.join(s))
write_urdf(os.path.join(HERE,'kr16_type.urdf'))
# NOTE: the fixed post-joint carries the offset+d, the next pre-joint starts at 'tcp'-named link; rename chain links so each stage is unique
txt=open(os.path.join(HERE,'kr16_type.urdf')).read()
for i in range(5): txt=txt.replace(f'post{i+1}',f'stage{i+1}')
# chain: stage_i is the parent of the next pre joint
for i in range(1,6): txt=txt.replace(f'<parent link="stage{i-1+1}"/><child link="frame{i+1}"/>',f'<parent link="stage{i}"/><child link="frame{i+1}"/>')
open(os.path.join(HERE,'kr16_type.urdf'),'w').write(txt)
open(os.path.join(HERE,'kr16_type.srdf'),'w').write('<?xml version="1.0"?>\n<robot name="kr16_type">\n  <group name="manipulator"><chain base_link="base_link" tip_link="tcp"/></group>\n  <group_state name="ready" group="manipulator">'+''.join(f'<joint name="joint_{i+1}" value="{v}"/>' for i,v in enumerate([0,-1.5707963267948966,1.5707963267948966,0,0,0]))+'</group_state>\n  <disable_collisions link1="base_link" link2="link1" reason="Adjacent"/>\n</robot>\n')
model=pin.buildModelFromUrdf(os.path.join(HERE,'kr16_type.urdf')); data=model.createData(); FID=model.getFrameId('tcp')
assert model.nq==6,model.nq
def fk_pin(q):
    pin.forwardKinematics(model,data,q); pin.updateFramePlacements(model,data); M=data.oMf[FID]
    T=np.eye(4); T[:3,:3]=M.rotation; T[:3,3]=M.translation*1000; return T
def fk_orig(q): return m.fk(q)
def rerr(Ra,Rb): return float(np.linalg.norm(pin.log3(Ra@Rb.T)))
# ---- Table A9.1 forward kinematics
rng=np.random.default_rng(20261221); N=2000
Q=rng.uniform(LO,HI,(N,6)); ep=[];eo=[];em=[]
for q in Q:
    a,b=fk_orig(q),fk_pin(q); ep.append(np.linalg.norm(a[:3,3]-b[:3,3])); eo.append(rerr(a[:3,:3],b[:3,:3])); em.append(np.abs(a-b)[:3,:].max())
ep,eo=np.array(ep),np.array(eo)
print('== A9.1 Forward kinematics, 2000 random in-limit configurations')
print(f'position error mm: max {ep.max():.3e}  mean {ep.mean():.3e}')
print(f'orientation error rad: max {eo.max():.3e}  mean {eo.mean():.3e}')
q0=np.deg2rad([0,-80,80,0,45,0]); print('start config TCP orig',fk_orig(q0)[:3,3].round(4),'urdf',fk_pin(q0)[:3,3].round(4))
q1=np.deg2rad([0,-90,90,0,0,0]); print('ready config TCP orig',fk_orig(q1)[:3,3].round(4),'urdf',fk_pin(q1)[:3,3].round(4))
TOLP,TOLO=1e-6,1e-9
print('A9.1 decision (tol 1e-6 mm, 1e-9 rad):','PASS' if ep.max()<TOLP and eo.max()<TOLO else 'FAIL')
# joint limits check
print('limits in URDF match LOWER/UPPER:',all(abs(model.lowerPositionLimit[i]-LO[i])<1e-12 and abs(model.upperPositionLimit[i]-HI[i])<1e-12 for i in range(6)))
# ---- trackers
LAM=1e-2; CLIP=np.deg2rad(3.0)
def err_vec(Tc,Tt):
    return np.concatenate([(Tt[:3,3]-Tc[:3,3])/1000.0,pin.log3(Tt[:3,:3]@Tc[:3,:3].T)])
def jac_orig(q):
    h=1e-6; T0=fk_orig(q); J=np.zeros((6,6))
    for j in range(6):
        dq=q.copy(); dq[j]+=h; Tp=fk_orig(dq); J[:3,j]=(Tp[:3,3]-T0[:3,3])/1000/h
        J[3:,j]=pin.log3(Tp[:3,:3]@T0[:3,:3].T)/h
    return J
def jac_pin(q):
    pin.computeJointJacobians(model,data,q); pin.updateFramePlacements(model,data)
    return pin.getFrameJacobian(model,data,FID,pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
def track(q0,Ts,fk,jac):
    q=q0.copy(); path=[q.copy()]
    for k in range(1,len(Ts)):
        for it in range(10):
            Tc=fk(q); e=err_vec(Tc,Ts[k])
            if np.abs(e[:3]).max()<1e-4 and np.abs(e[3:]).max()<1e-3: break
            J=jac(q); dq=J.T@np.linalg.solve(J@J.T+LAM**2*np.eye(6),e); mm=np.abs(dq).max(); q=q+dq*min(1,CLIP/max(mm,1e-12))
        path.append(q.copy())
    return np.array(path)
S={'cubic':lambda u:3*u**2-2*u**3,'quintic':lambda u:10*u**3-15*u**4+6*u**5}
def offsets(path,sc):
    s=S[sc](np.linspace(0,1,101))
    if path=='forward': return np.stack([80*s,0*s,40*s],1)
    if path=='lateral': return np.stack([0*s,70*s,25*s],1)
    th=2*np.pi*s; return np.stack([-40+40*np.cos(th),40*np.sin(th),0*s],1)
def poses(T0,p,sc):
    out=[]
    for o in offsets(p,sc):
        T=T0.copy(); T[:3,3]=T0[:3,3]+o; out.append(T)
    return out
def metrics(P,Ts,dt=5.0/100):
    inl=((P>=LO-1e-9)&(P<=HI+1e-9)).all()
    # Cartesian reconstruction error always with the ORIGINAL model
    ce=max(np.linalg.norm(fk_orig(q)[:3,3]-T[:3,3]) for q,T in zip(P,Ts)); cax=max(np.abs(fk_orig(q)[:3,3]-T[:3,3]).max() for q,T in zip(P,Ts)); oe=max(rerr(fk_orig(q)[:3,:3],T[:3,:3]) for q,T in zip(P,Ts))
    stp=np.abs(np.diff(P,axis=0)); v=np.degrees(stp.max(axis=1))/dt if False else np.degrees(stp)/dt
    a=np.degrees(np.diff(np.diff(P,axis=0),axis=0))/dt**2
    smin=min(np.linalg.svd(jac_pin(q),compute_uv=False)[-1] for q in P)
    ok=inl and cax<0.1 and oe<1e-3 and np.degrees(stp.max())<=10
    return dict(ok=bool(ok),inl=bool(inl),ce=ce,oe=oe,maxstep=np.degrees(stp.max()),vmax=v.max(),amax=np.abs(a).max(),smin=smin)
print('\n== Paths from the Stage-1 style start configuration, every start vector (10)')
T0=fk_orig(q0); starts=np.array([s['q'] for s in FI.enumerate_ik_fast(T0)])
print('start vectors',len(starts))
rows=[]
for p in ('forward','lateral','circular'):
    for sc in ('cubic','quintic'):
        Ts=poses(T0,p,sc)
        for vi,qs in enumerate(starts):
            Po=track(qs,Ts,fk_orig,jac_orig); Pp=track(qs,Ts,fk_pin,jac_pin)
            mo,mp=metrics(Po,Ts),metrics(Pp,Ts)
            rows.append(dict(path=p,scale=sc,vec=vi,o=mo,p=mp,dq=np.degrees(np.abs(Po-Pp).max())))
import json
print('\n== A9.2/A9.3 outcome agreement (success = in limits, 0.1 mm, 1e-3 rad, step<=10 deg)')
for p in ('forward','lateral','circular'):
    for sc in ('cubic','quintic'):
        R=[r for r in rows if r['path']==p and r['scale']==sc]
        so=sum(r['o']['ok'] for r in R); sp=sum(r['p']['ok'] for r in R); ag=sum(r['o']['ok']==r['p']['ok'] for r in R)
        print(f"{p:9s}{sc:8s} original {so}/{len(R)}  independent {sp}/{len(R)}  agree {ag}/{len(R)}  max joint diff {max(r['dq'] for r in R):.2e} deg  viol(orig/ind) {sum(not r['o']['inl'] for r in R)}/{sum(not r['p']['inl'] for r in R)}")
print('\n== A9.4 joint velocity and acceleration of feasible runs (5 s, 101 waypoints)')
for p in ('forward','lateral','circular'):
    for sc in ('cubic','quintic'):
        R=[r for r in rows if r['path']==p and r['scale']==sc and r['o']['ok'] and r['p']['ok']]
        if not R: print(p,sc,'none feasible in both'); continue
        print(f"{p:9s}{sc:8s} n={len(R)} vmax orig {max(r['o']['vmax'] for r in R):.1f} ind {max(r['p']['vmax'] for r in R):.1f} deg/s ; amax orig {max(r['o']['amax'] for r in R):.1f} ind {max(r['p']['amax'] for r in R):.1f} deg/s2 ; max step {max(r['o']['maxstep'] for r in R):.2f}/{max(r['p']['maxstep'] for r in R):.2f} deg")
print('\n== A9.5 singularity proximity (min singular value of the 6x6 Jacobian, mixed units) and Cartesian reconstruction')
for p in ('forward','lateral','circular'):
    for sc in ('cubic','quintic'):
        R=[r for r in rows if r['path']==p and r['scale']==sc and r['o']['ok'] and r['p']['ok']]
        if not R: continue
        print(f"{p:9s}{sc:8s} smin orig {min(r['o']['smin'] for r in R):.4f} ind {min(r['p']['smin'] for r in R):.4f}; max Cartesian error mm orig {max(r['o']['ce'] for r in R):.4f} ind {max(r['p']['ce'] for r in R):.4f}")
