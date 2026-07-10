"""Honest-ceiling probe on the NON-CIRCULAR re-simulated MJX grasp-hold labels.
Fast version: flushed prints, capped GBT, LOMO over all 19 materials on the
DECISIVE subset (the headline regime). Reads sim_labels.npy (LCP outcome).
"""
import json, sys, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score
from scipy.stats import wilcoxon

def P(*a): print(*a, flush=True)
R = "/path/to/material-aware-grasping"
GEOM = ["antipodal_min","antipodal_left","antipodal_right","grasp_width_mesh",
        "width_slack","normal_disagreement","moment_arm","logV"]

b = pd.read_csv(f"{R}/cache/resim_v2_mjx/base_grasps_sim.csv")
L = np.load(f"{R}/cache/resim_v2_mjx/sim_labels.npy").astype(int)
meta = json.load(open(f"{R}/cache/resim_v2_mjx/physics_table.json"))
mats = meta["materials"]; M=len(mats); RAW=np.asarray(meta["raw"],float)
ok=b.dropna(subset=GEOM).index.to_numpy(); b=b.loc[ok].reset_index(drop=True); L=L[ok]
G=b[GEOM].to_numpy(float); n=len(b)
dec=(L.min(1)==0)&(L.max(1)==1)
P(f"n={n} M={M} pos={L.mean():.3f} decisive={dec.mean():.3f} (n_dec={dec.sum()})")
Gz=StandardScaler().fit_transform(G)
gidx=np.where(dec)[0]; allg=np.arange(n)

def zrows(raw,keep):
    s=raw[keep];mu=s.mean(0);sd=s.std(0);sd[sd==0]=1;return (raw-mu)/sd
def expand(gr,km):
    return np.repeat(gr,len(km)),np.tile(km,len(gr))
MAJ={mats[mi]:max(L[gidx,mi].mean(),1-L[gidx,mi].mean()) for mi in range(M)}

f_geom=lambda g,a:g
f_lin =lambda g,a:np.hstack([g,a])
def f_int(g,a):
    cross=(g[:,:,None]*a[:,None,:]).reshape(len(g),-1)
    return np.hstack([g,a,cross])
LR=lambda:LogisticRegression(max_iter=1500,C=1.0)
GBT=lambda:HistGradientBoostingClassifier(max_iter=200,max_depth=4,learning_rate=0.1,
        l2_regularization=1.0,random_state=0,early_stopping=False)

def lomo(mf,md,train=allg,ev=gidx,cap_train=None,rng=None):
    accs={}
    for mi in range(M):
        keep=[k for k in range(M) if k!=mi]; z=zrows(RAW,keep)
        tgr=train
        tg,tm=expand(tgr,keep); ytr=L[tg,tm]
        if cap_train and len(tg)>cap_train:
            idx=(rng or np.random.default_rng(0)).choice(len(tg),cap_train,replace=False)
            tg,tm=tg[idx],tm[idx]; ytr=L[tg,tm]
        Xtr=mf(Gz[tg],z[tm])
        eg=ev; em=np.full(len(eg),mi); Xte=mf(Gz[eg],z[em]); yte=L[eg,em]
        if len(np.unique(ytr))<2: accs[mats[mi]]=np.nan; continue
        c=md(); c.fit(Xtr,ytr); p=c.predict_proba(Xte)[:,1]
        accs[mats[mi]]=accuracy_score(yte,p>=0.5)
    return accs
def gaps(accs): return np.array([accs[m]-MAJ[m] for m in mats])
def wp(a,bb):
    d=a-bb;d=d[~np.isnan(d)]
    if np.allclose(d,0): return 1.0
    try: return float(wilcoxon(a,bb).pvalue)
    except Exception: return float("nan")

P("\n=== PROBE 1: LINEARITY (LOMO decisive, gap-over-majority) ===")
a_blind=lomo(f_geom,LR); P(f"  blind_geomonly_LR   gap={np.nanmean(gaps(a_blind)):+.4f}")
a_lin  =lomo(f_lin,LR);  P(f"  raw_lin_LR          gap={np.nanmean(gaps(a_lin)):+.4f}")
a_int  =lomo(f_int,LR);  P(f"  raw_bilinear_LR     gap={np.nanmean(gaps(a_int)):+.4f}")
a_gbt  =lomo(f_lin,GBT,cap_train=120000); P(f"  raw_GBT(nonparam)   gap={np.nanmean(gaps(a_gbt)):+.4f}")
gB,gL,gI,gG=gaps(a_blind),gaps(a_lin),gaps(a_int),gaps(a_gbt)
P("\n  --- headroom decomposition (paired over 19 materials) ---")
P(f"  material signal      raw_lin - blind    : {np.nanmean(gL-gB):+.4f}  p={wp(gL,gB):.2e}")
P(f"  geomXmat interaction raw_bilin - raw_lin : {np.nanmean(gI-gL):+.4f}  p={wp(gI,gL):.2e}")
P(f"  full nonlin ceiling  raw_GBT - raw_lin   : {np.nanmean(gG-gL):+.4f}  p={wp(gG,gL):.2e}")
P(f"  beyond-bilinear      raw_GBT - raw_bilin : {np.nanmean(gG-gI):+.4f}  p={wp(gG,gI):.2e}")

P("\n=== PROBE 2: DATA-EFFICIENCY (bilinear - lin gap vs train grasps) ===")
rng=np.random.default_rng(0)
for frac in [0.03,0.1,0.3,1.0]:
    ntr=max(60,int(frac*n)); tg=rng.choice(allg,ntr,replace=False)
    gl=gaps(lomo(f_lin,LR,train=tg)); gi=gaps(lomo(f_int,LR,train=tg))
    P(f"  n_train_grasps={ntr:5d} (frac {frac:.2f})  lin={np.nanmean(gl):+.4f}  bilin={np.nanmean(gi):+.4f}  d={np.nanmean(gi-gl):+.4f}")

P("\n=== PROBE 3: PARTIAL-ATTRIBUTE ROBUSTNESS (impute missing attr at test) ===")
def lomo_part(drop):
    accs={}
    for mi in range(M):
        keep=[k for k in range(M) if k!=mi]; z=zrows(RAW,keep)
        tg,tm=expand(allg,keep); Xtr=f_lin(Gz[tg],z[tm]); ytr=L[tg,tm]
        eg=gidx; em=np.full(len(eg),mi); zt=z.copy()
        for di in drop: zt[mi,di]=0.0
        Xte=f_lin(Gz[eg],zt[em]); yte=L[eg,em]
        if len(np.unique(ytr))<2: accs[mats[mi]]=np.nan; continue
        c=LR(); c.fit(Xtr,ytr); accs[mats[mi]]=accuracy_score(yte,c.predict_proba(Xte)[:,1]>=0.5)
    return accs
gf=gaps(lomo_part([])); ge=gaps(lomo_part([2,3])); gr=gaps(lomo_part([0])); gm=gaps(lomo_part([1]))
P(f"  full 4-attr   gap={np.nanmean(gf):+.4f}")
P(f"  missing e,H   gap={np.nanmean(ge):+.4f}  cost={np.nanmean(ge-gf):+.4f}")
P(f"  missing rho   gap={np.nanmean(gr):+.4f}  cost={np.nanmean(gr-gf):+.4f}")
P(f"  missing mu    gap={np.nanmean(gm):+.4f}  cost={np.nanmean(gm-gf):+.4f}")

P("\n=== PROBE 4: OOD by density (edge vs interior materials, raw_lin LOMO) ===")
order=np.argsort(RAW[:,0]); edge=set(order[:3].tolist()+order[-3:].tolist())
interior=[i for i in range(M) if i not in edge]
g_all=gaps(a_lin)
P(f"  interior(mid-rho) mean gap={np.nanmean(g_all[interior]):+.4f}")
P(f"  edge(extreme-rho) mean gap={np.nanmean(g_all[list(edge)]):+.4f}")
P(f"  edge materials: {[mats[i] for i in sorted(edge)]}")

P("\n=== PROBE 5: CALIBRATION (ECE, LOMO decisive, pooled) ===")
def ece(y,p,bins=10):
    edg=np.linspace(0,1,bins+1);e=0.0
    for i in range(bins):
        m=(p>=edg[i])&(p<edg[i+1])
        if m.sum(): e+=abs(p[m].mean()-y[m].mean())*m.sum()
    return e/len(y)
def pool(md,cap=None,rng=None):
    Pr=[];Y=[]
    for mi in range(M):
        keep=[k for k in range(M) if k!=mi]; z=zrows(RAW,keep)
        tg,tm=expand(allg,keep); ytr=L[tg,tm]
        if cap and len(tg)>cap:
            idx=(rng or np.random.default_rng(0)).choice(len(tg),cap,replace=False); tg,tm=tg[idx],tm[idx]; ytr=L[tg,tm]
        Xtr=f_lin(Gz[tg],z[tm])
        eg=gidx;em=np.full(len(eg),mi);Xte=f_lin(Gz[eg],z[em]);yte=L[eg,em]
        if len(np.unique(ytr))<2: continue
        c=md();c.fit(Xtr,ytr);Pr.append(c.predict_proba(Xte)[:,1]);Y.append(yte)
    return np.concatenate(Y),np.concatenate(Pr)
yL,pL=pool(LR); yG,pG=pool(GBT,cap=120000)
P(f"  raw_lin_LR  ECE={ece(yL,pL):.4f} acc={accuracy_score(yL,pL>=.5):.4f} auc={roc_auc_score(yL,pL):.4f}")
P(f"  raw_GBT     ECE={ece(yG,pG):.4f} acc={accuracy_score(yG,pG>=.5):.4f} auc={roc_auc_score(yG,pG):.4f}")
P("\nDONE.")
