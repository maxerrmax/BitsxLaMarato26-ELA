"""Anàlisis de sensibilitat, únicament amb els 5 folds de data_proc/train."""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression

from src.features_pipeline import (FEATURE_SETS, MES, auc_t, build_landmarks, calib_ece_aj,
                                   cif, expandeix, load_split_bundle)
from src.train_final import make_xgb, make_xgb_joint, make_hgb_mono

TRIAL = {"mesos_estudi", "branca_activa", "n_visites"}
FEATURES = [c for c in FEATURE_SETS["v5_full"] if c not in TRIAL]
BULBAR = {"Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "bulbar3", "pend_bulbar",
          "pend_bulbar_90d", "accel_bulbar", "bulbar_ratio", "dfs_inici", "pend_Q3"}
FOLDS = range(5)


def export(task, rows, lines):
    folder = Path("results")/task
    folder.mkdir(exist_ok=True, parents=True)
    table = pd.DataFrame(rows)
    table.to_csv(folder/"metriques.csv",index=False)
    summary = "\n".join(["PRO-ACT. CV per pacient, només entrenament. AUC amb controls lliures a l'horitzó.",
                         *lines, table.round(5).to_string(index=False)])+"\n"
    (folder/"resum.txt").write_text(summary,encoding="utf8")
    print(summary,flush=True)


def metrics(df, p, k=1, h=6):
    auc,n = auc_t(p,df,k,h)
    ece,pm,aj = calib_ece_aj(p,df,k,h)
    return dict(auc=auc,ece=ece,pred=pm,aj=aj,events=n)


def landmarks(bundle, name):
    lm = build_landmarks(bundle, name, censor_mode="mid").reset_index(drop=True)
    assert lm.groupby("subject_id").fold.nunique().max()==1
    assert set(lm.fold)==set(FOLDS)
    print(name, len(lm), lm.subject_id.nunique(), flush=True)
    return lm


def bridge_fold(lm, fold, sigma, reps):
    tr,va = lm[lm.fold!=fold], lm[lm.fold==fold].copy()
    base = [c for c in FEATURES if c not in BULBAR]
    preds = []
    for cols in (base, base+["bulbar3"]):
        m = make_xgb("gastro_proc",n_jobs=3).fit(*expandeix(tr,cols))
        preds.append(cif(m,va,cols,H=6)[:,5,1])
    truth = va.bulbar3.to_numpy(copy=True)
    # Mateix error latent per persona a totes les seves visites i per als tres escenaris.
    codes, ids = pd.factorize(va.subject_id)
    rng = np.random.default_rng(42+fold)
    noises = rng.normal(size=(reps,len(ids)))[:, codes]
    for mult in (1,1.5,2):
        for z in noises:
            va["bulbar3"] = np.clip(truth+mult*sigma*z,0,12)
            preds.append(cif(m,va,cols,H=6)[:,5,1])
    return va.index.to_numpy(), np.array(preds)


def pont(bundle):
    a = pd.read_csv("results/audit_veu/dsp.csv")
    sigma = a.loc[a.prova.str.startswith("DSP54") & a.metrica.eq("rmse"),"valor"].item()
    assert 0<sigma<12
    lm = landmarks(bundle,"gastro_proc")
    reps = 20
    preds = np.empty((2+3*reps,len(lm)))
    for idx, p in Parallel(n_jobs=5)(delayed(bridge_fold)(lm,i,sigma,reps) for i in FOLDS):
        preds[:,idx] = p
    rows = []
    for name, split in zip(["sense_bulbar","bulbar3_mesurat","x1","x1.5","x2"],
                           np.split(preds,[1,2,2+reps,2+2*reps])):
        scores = pd.DataFrame([metrics(lm,p) for p in split])
        rows.append(dict(escenari=name,n_reps=len(split),rmse_oof=sigma,sd_mc=scores.auc.std(ddof=0),
                         **scores.mean().to_dict()))
    for r in rows:
        r["guany_auc"] = r["auc"]-rows[0]["auc"]
        r["fraccio"] = r["guany_auc"]/(rows[1]["auc"]-rows[0]["auc"])
    export("pont",rows,["Simulació XGBoost de gastrostomia a 6 mesos. No hi ha àudios vinculats a PRO-ACT.",
        "Es reentrena sense ítems ni derivats bulbars i es compara amb afegir només bulbar3.",
        "Si la veu estimés bulbar3 amb aquest error, recuperaríem la fracció indicada del guany d'AUC.",
        "Soroll normal additiu per persona, truncat a [0,12]. Es conserven els buits. SD Monte Carlo, no IC."])


def joint_fold(df, fold):
    tr,va = df[df.fold!=fold],df[df.fold==fold]
    model = make_xgb_joint(n_jobs=3).fit(*expandeix(tr,FEATURES))
    return va.index.to_numpy(), cif(model,va,FEATURES,n_classes=4)


def mort(bundle):
    rows = []
    pac = bundle["pac"]
    for name in ("joint_proc","joint_nec"):
        lm = landmarks(bundle,name)
        last = lm.subject_id.map(pac.t_ult_alsfrs)
        late = lm.causa.eq(3) & (lm.subject_id.map(pac.Td) > last)
        alt = lm.copy()
        alt.loc[late,"causa"] = 0
        # Mateix mínim d'un dia que a build_landmarks quan L és l'última visita.
        alt.loc[late,"T"] = (last[late]-lm.L[late]).clip(lower=1)/MES
        assert (alt["T"]<=lm["T"]).all()
        for policy, df in [("original",lm),("censura",alt)]:
            p = np.empty((len(df),12,4))
            for idx, pred in Parallel(n_jobs=5)(delayed(joint_fold)(df,i) for i in FOLDS):
                p[idx] = pred
            for k, cause in enumerate(["nutricio","respiracio","mort"],1):
                for h in (6,12):
                    rows.append(dict(model=name,versio=policy,causa=cause,mesos=h,
                                     n_pac=lm.subject_id.nunique(),n_lm=len(lm),
                                     pac_afectats=lm[late].subject_id.nunique(),lm_afectats=late.sum(),
                                     **metrics(df,p[:,h-1,k],k,h)))
    export("mort",rows,["XGBoost reajustat per política i fold. Mateixos pacients i visites.",
        "Només si la mort guanya i és posterior a l'última ALSFRS, es censura en aquella visita.",
        "Incidència AJ i ECE per decils sobre visites. AUC buida si hi ha menys de 10 casos o controls."])


def ipcw(df, h=6):
    """G(t-) de la censura dins de la mostra de calibratge. Mort coneguda = no cas."""
    t, c = df["T"].to_numpy(), df.causa.to_numpy()
    times, inv, counts = np.unique(t,return_inverse=True,return_counts=True)
    risk = counts[::-1].cumsum()[::-1]
    cens = np.bincount(inv,weights=(c==0))
    surv = np.r_[1., np.cumprod(1-cens/risk)]
    g = surv[np.searchsorted(times,np.minimum(t,h),side="left")]
    known = (t>h) | (c!=0)
    assert (g[known]>0).all()
    return known, ((t<=h)&(c==1)).astype(int)[known], 1/g[known]


def bulbar_fit(lm, held, specific):
    mask = lm.fold.isin(held)
    group = lm.inici_bulbar.eq(1)
    tr = lm[~mask & group] if specific else lm[~mask]
    va = lm[mask & group]
    m = make_hgb_mono("gastro_proc",FEATURES).fit(*expandeix(tr,FEATURES))
    return held, specific, va.index.to_numpy(), cif(m,va,FEATURES,H=6)[:,5,1]


def recalibrate(lm):
    # Cada parell (i,j) serveix per a dos ajustos interns, sense veure i ni j.
    fits = [((i,),s) for i in FOLDS for s in (False,True)]
    fits += [(pair,False) for pair in combinations(FOLDS,2)]
    results = Parallel(n_jobs=5)(delayed(bulbar_fit)(lm,held,s) for held,s in fits)
    sub = lm[lm.inici_bulbar==1].copy()
    for held,specific,idx,p in results:
        if len(held)==1:
            sub.loc[idx,"especific" if specific else "global"] = p
        else:
            for i in held:
                use = sub.loc[idx,"fold"].to_numpy()!=i
                sub.loc[idx[use],f"inner_{i}"] = p[use]
    coeffs = []
    for i in FOLDS:
        tr,va = sub[sub.fold!=i],sub[sub.fold==i]
        assert va[f"inner_{i}"].isna().all()
        mask,y,w = ipcw(tr)
        x = logit(tr[f"inner_{i}"].to_numpy().clip(1e-6,1-1e-6))[mask,None]
        model = LogisticRegression(penalty=None, tol=1e-9).fit(x,y,sample_weight=w)
        a,b = model.intercept_[0],model.coef_[0,0]
        sub.loc[va.index,"recalibrat"] = expit(a+b*logit(va["global"].clip(1e-6,1-1e-6)))
        coeffs.append(dict(fold=i,intercept=a,pendent=b,n_cal=tr.subject_id.nunique()))
    return sub.reset_index(drop=True),coeffs


def bulbar(bundle):
    sub,coeffs = recalibrate(landmarks(bundle,"gastro_proc"))
    models = ["global","recalibrat","especific"]
    assert np.isfinite(sub[models]).all().all()
    def score(df):
        return np.array([[r[k] for k in ("auc","ece","pred","aj")]
                         for r in (metrics(df,df[m].to_numpy()) for m in models)])
    point = score(sub)
    groups = list(sub.groupby("subject_id").indices.values())
    rng = np.random.default_rng(42)
    boot = np.stack([score(sub.iloc[np.concatenate([groups[j] for j in sample])])
                     for sample in rng.integers(len(groups),size=(1000,len(groups)))])
    rows = []
    for i, model in enumerate(models):
        for j,metric in enumerate(["auc","ece","pred","aj"]):
            low,high = np.percentile(boot[:,i,j],[2.5,97.5])
            dl,dh = np.percentile(boot[:,i,j]-boot[:,0,j],[2.5,97.5])
            rows.append(dict(model=model,metrica=metric,valor=point[i,j],ic025=low,ic975=high,
                             canvi=point[i,j]-point[0,j],canvi025=dl,canvi975=dh,
                             pacients=len(groups),visites=len(sub)))
    export("bulbar",rows,["Inici bulbar, gastrostomia a 6 mesos. HistGBM monotònic global o específic.",
        "Recalibratge logístic amb intercept i pendent sobre OOF internes dels quatre folds restants.",
        "IPCW marginal dins del calibratge, supòsit de censura independent. Mort competitiva com a no cas.",
        "IC95% bootstrap aparellat per pacient (1000), OOF fixes. Canvi respecte al global.",
        pd.DataFrame(coeffs).round(5).to_string(index=False)])
    pd.DataFrame(coeffs).to_csv("results/bulbar/coeficients.csv",index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task",choices=["pont","mort","bulbar"])
    task = parser.parse_args().task
    bundle = load_split_bundle("data_proc/train")
    assert len(bundle["pac"])==7800 and bundle["pac"].index.is_unique
    globals()[task](bundle)


if __name__=="__main__":
    main()
