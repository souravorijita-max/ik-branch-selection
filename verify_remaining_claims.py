"""Independent recomputation of three claims that the first audit had only read from stored files (exploratory audit script).
(1) 62.2% branch recovery excluding the generating branch: repeats the 20-restart experiment of confirmatory/restarts_confirm.py with the same seed and counts branches other than the generating one.
(2) Holm correction of the four secondary contrasts of the branch-level analysis: sign-flip p-values recomputed from confirm_policy_scores_branch_8paths.csv, Holm applied by hand.
The tie-breaking expectation (+5.06 [+3.31, +6.90]) is recomputed by confirmatory/tie_sensitivity.py (re-run, output identical to the stored text).
Usage: python3 -I verify_remaining_claims.py"""
import os,sys,pickle
HERE=os.path.dirname(os.path.abspath(__file__)); CONF=os.path.join(os.path.dirname(HERE),'confirmatory')
sys.path[:0]=[os.path.join(CONF,'source'),CONF]
import numpy as np,pandas as pd
import rehab_reaching_study as m
os.chdir(CONF)
ex=pickle.load(open('exact_solutions.pkl','rb')); wrap=lambda a:np.remainder(a+np.pi,2*np.pi)-np.pi
rng=np.random.default_rng(20261221); margin=0.10*(m.UPPER-m.LOWER); found=0; found_nogen=0; total=0; total_nogen=0; gen_found=0
for cid,d in ex.items():
    q_ref=d['q0']; T0=m.fk(q_ref); sols=d['sols']; hit=set()
    dmg=[np.linalg.norm(np.rad2deg(wrap(q_ref-s['q']))) for s in sols]; gen_branch=sols[int(np.argmin(dmg))]['branch']
    for r in range(20):
        seed=q_ref.copy() if r==0 else rng.uniform(m.LOWER+margin,m.UPPER-margin)
        q,ok,it,why=m.ik_dls(T0,seed)
        if not ok: continue
        dm=[np.linalg.norm(np.rad2deg(wrap(q-s['q']))) for s in sols]; k=int(np.argmin(dm))
        if dm[k]<1.0: hit.add(sols[k]['branch'])
    br={s['branch'] for s in sols}; found+=len(hit); total+=len(br); gen_found+=int(gen_branch in hit)
    found_nogen+=len(hit-{gen_branch}); total_nogen+=len(br-{gen_branch})
print(f'(1) all branches: {found}/{total} = {found/total*100:.2f}%; generating branch recovered in {gen_found}/150 poses; excluding it: {found_nogen}/{total_nogen} = {found_nogen/total_nogen*100:.2f}%')
S=pd.read_csv('confirm_policy_scores_branch_8paths.csv',index_col=0); print('(2) columns',S.columns.tolist())
rg=np.random.default_rng(11)
def p(x,n=400000):
    out=0
    for _ in range(n//50000):
        s=rg.choice([-1,1],size=(50000,len(x))); out+=(np.abs((s*x).mean(axis=1))>=abs(x.mean())-1e-15).sum()
    return (out+1)/(n+1)
pairs=[('P3','RANDOM'),('G','RANDOM'),('P2','P3'),('P2','G')]
cols=[c for c in S.columns]
ps={}
for a,b in pairs:
    if a in cols and b in cols: ps[f'{a}-{b}']=p((S[a]-S[b]).values)
print('   raw sign-flip p:',{k:round(v,4) for k,v in ps.items()})
ks=sorted(ps,key=ps.get); adj={}; run=0
for i,k in enumerate(ks): run=max(run,min(1,(len(ks)-i)*ps[k])); adj[k]=run
print('   Holm-adjusted p (step-down, monotone):',{k:round(v,4) for k,v in adj.items()})
