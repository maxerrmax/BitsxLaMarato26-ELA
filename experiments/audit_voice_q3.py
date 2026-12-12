"""VOC-ALS. Executar des de l'arrel amb python -m experiments.audit_voice_q3 dsp|praat_local.
El DSP requereix la memòria cau de src/voice_features.py. Praat usa src/04_veu.py.
"""
import argparse
import io
import os
import runpy
import tempfile
import zipfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import (KFold, RepeatedStratifiedKFold, StratifiedKFold,
                                     GridSearchCV)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = Path("results/audit_veu")
PRIVATE = Path("data_proc")
B = 2000
SEED = 42
# Una única família, sense selecció supervisada de columnes. Graella reduïda.
CS = [.01, .03, .1, .3, 1., 3.]


def estimate(y, pred, stat, groups=None):
    """Bootstrap per ID de la mateixa estadística que el valor central, amb OOF fixes."""
    rng = np.random.default_rng(SEED)
    def score(w):
        if stat == "rho":
            ii = np.repeat(np.arange(len(y)), w)
            return spearmanr(y[ii], pred[ii]).statistic
        if stat == "rmse":
            return np.sqrt(np.average((y-pred)**2, weights=w))
        # AUC per comparacions cas-control amb empats i multiplicitats bootstrap.
        pos, neg = y == 1, y == 0
        diff = pred[:, pos, None] - pred[:, None, neg]
        m = (diff > 0) + .5 * (diff == 0)
        if groups is None:
            return np.average(m.mean(axis=0), weights=w[pos, None]*w[None, neg])
        same = groups[:, pos, None] == groups[:, None, neg]
        a = w[pos, None]*w[None, neg]
        ratios = []
        for g in range(5):
            weight = a * same * (groups[:, pos, None] == g)
            den = weight.sum(axis=(1, 2))
            ratios.extend((m * weight).sum(axis=(1, 2))[den>0] / den[den>0])
        return np.mean(ratios)
    val = score(np.ones(len(y), int))
    boot = [score(w) for w in rng.multinomial(len(y), np.full(len(y), 1/len(y)), size=B)]
    lo, hi = np.nanpercentile(boot, [2.5, 97.5])
    return dict(metrica=stat, valor=val, ic025=lo, ic975=hi, n=len(y))


def classifier(C):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, max_iter=2000))


def search(seed):
    return GridSearchCV(classifier(1), {"logisticregression__C": CS}, scoring="roc_auc",
                        cv=StratifiedKFold(4, shuffle=True, random_state=seed), error_score="raise")


def predictions(x, y, C=None, reps=5):
    out = np.empty((reps, len(y)))
    folds = np.empty_like(out, dtype=int)
    outer = RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=SEED)
    for i, (tr, va) in enumerate(outer.split(x, y)):
        model = classifier(C) if C is not None else search(SEED+i)
        model.fit(x[tr], y[tr])
        out[i//5, va] = model.predict_proba(x[va])[:, 1]
        folds[i//5, va] = i%5
    return out, folds


def permute(i, x, y):
    yy = np.random.default_rng(1000+i).permutation(y)
    p, _ = predictions(x, yy)
    return ((rankdata(p, axis=1)[:, yy==1].sum(axis=1) - yy.sum()*(yy.sum()+1)/2)
            / (yy.sum()*(len(yy)-yy.sum()))).mean()


def regression(x, y, original=False):
    if original:
        from sklearn.model_selection import RepeatedKFold
        scores = []
        for tr, va in RepeatedKFold(n_splits=5, n_repeats=5, random_state=42).split(x):
            rf = RandomForestRegressor(n_estimators=200, max_depth=2, min_samples_leaf=5, random_state=42)
            pred = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), rf).fit(x[tr], y[tr]).predict(x[va])
            scores.append(spearmanr(y[va], pred).statistic)
        return np.mean(scores)
    p = np.zeros(len(y))
    for tr, va in KFold(5, shuffle=True, random_state=42).split(x):
        pipe = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())
        model = GridSearchCV(pipe, {"ridge__alpha": [1., 10., 100., 1000.]},
                             cv=KFold(4, shuffle=True, random_state=43), scoring="neg_mean_squared_error")
        p[va] = model.fit(x[tr], y[tr]).predict(x[va]).clip(0, 12)
    return p


def report(rows, name, lines):
    df = pd.DataFrame(rows)
    df.to_csv(OUT/f"{name}.csv", index=False)
    summary = "\n".join(lines + ["IC95% condicionals a prediccions OOF, 2000 remostreigs per persona.",
                df.round(5).to_string(index=False)])
    (OUT/f"{name}.txt").write_text(summary+"\n", encoding="utf8")
    print(summary, flush=True)


def dsp(jobs, sensitivity=False):
    d = pd.read_csv(PRIVATE/"vocals_wav_features.csv")
    assert d.ID.is_unique and d.ID.notna().all()
    d = d[d.Category.str.strip().str.upper()=="ALS"].reset_index(drop=True)
    cols = [c for c in d if c.startswith(("vowel_", "ddk_")) or c=="mpt_to_age_ratio"]
    strict = [c for c in cols if "mpt" not in c and "n_syllables" not in c]
    assert len(cols)==60 and len(strict)==54 and d.Q3_Swallowing.notna().all()
    y = (d.Q3_Swallowing.to_numpy()<=3).astype(int)
    x = d[cols].to_numpy(float)
    xs = d[strict].to_numpy(float)
    rows = []
    if sensitivity:
        # La taxa DDK del company divideix pel MPT. També en depenen el quocient
        # PA/KA i la fracció de silenci. Excloem també pendents d'energia i fracció sonora.
        proxies = ("ddk_rate_", "pa_vs_ka", "silence_ratio", "rms_decay", "voiced_frac")
        reduced = [c for c in strict if not any(term in c for term in proxies)]
        for label, feats in [("sense derivats MPT",reduced)]:
            xx = d[feats].to_numpy(float)
            for target, col, threshold in [("Q3<=3","Q3_Swallowing",4),("FVC<70","FVC%",70)]:
                valid = d[col].notna().to_numpy()
                yy = (d.loc[valid,col].to_numpy()<threshold).astype(int)
                pp,_ = predictions(xx[valid],yy)
                rows.append(dict(prova=label+" "+target,variables=len(feats),**estimate(yy,pp,"auc")))
            b = d.bulbar3.to_numpy(float)
            rows.append(dict(prova=label+" bulbar3",variables=len(feats),
                             **estimate(b,regression(xx,b),"rho")))
        report(rows,"durada",["Sensibilitat addicional, no selecciona el model.",
            "També s'exclouen taxa DDK, PA/KA, fraccions de silenci i veu i pendents d'energia."])
        return
    p, f = predictions(x, y, .1)
    rows.append(dict(prova="original DSP 60 C=.1 mitjana folds", **estimate(y,p,"auc",f)))
    rows.append(dict(prova="DSP 60 C=.1 OOF 5x5", **estimate(y,p,"auc")))
    rows.append(dict(prova="DSP 60 C=.3 OOF 5x10", **estimate(y,predictions(x,y,.3,10)[0],"auc")))
    excel = list(d.filter(regex=r"^(meanF0Hz|stdevF0Hz|HNR|localJitter|localShimmer)_"))
    sex = d.Sex.astype(str).str.strip().str.upper().map({"M":1., "F":0., "MALE":1., "FEMALE":0.})
    combined = np.column_stack((d[excel], x, d.Age, sex))
    b = d.bulbar3.to_numpy(float)
    assert np.isfinite(b).all() and len(excel)==55
    rows.append(dict(prova="original RF combinat + demo, mitjana folds", metrica="rho",
                     valor=regression(combined, b, True), n=len(b)))
    mask = d["FVC%"].notna().to_numpy()
    fvc = d["FVC%"].to_numpy(float)[mask]
    mpt = d.ddk_mpt_mean.to_numpy(float)[mask]
    ok = np.isfinite(mpt)
    rows.append(dict(prova="DDK MPT vs FVC descriptiu", **estimate(fvc[ok],mpt[ok],"rho")))
    for name, xx in [("DSP60",x), ("DSP54 sense MPT ni recompte",xs)]:
        for target, a, yy in [("Q3<=3",xx,y), ("FVC<70 exploratori",xx[mask],(fvc<70).astype(int))]:
            pp, _ = predictions(a, yy)
            rows.append(dict(prova=f"{name} niuada {target}", casos=yy.sum(), **estimate(yy,pp,"auc")))
            if xx is xs and target=="Q3<=3":
                primary = rows[-1]
        bhat = regression(xx,b)
        for stat in ("rho","rmse"):
            rows.append(dict(prova=f"{name} niuada bulbar3", **estimate(b,bhat,stat)))
    print("Permutacions completes en curs",flush=True)
    null = np.asarray(joblib.Parallel(n_jobs=jobs)(
        joblib.delayed(permute)(i,xs,y) for i in range(100)))
    primary.update(permutacions=len(null), p_perm=(1+(null>=primary["valor"]).sum())/(len(null)+1),
                   mitjana_nul=null.mean())
    report(rows,"dsp",[
        "VOC-ALS transversal. La cerca original compara 4 blocs × (30 logístiques + 16 boscos) per objectiu.",
        "Imputació i escalat dins del fold. Selecció i puntuació originals comparteixen folds.",
        "La permutació original fixa el guanyador. train_voice també selecciona amb les mateixes OOF.",
        "Principal DSP54 amb logística L2, sis C interns, CV 5×5 externa i 4 interna.",
        "Cada permutació del principal refà particions, preprocessament, tria de C i ajust.",
        "FVC <70 fix al codi, origen del tall desconegut. Cap optimització del tall aquí.",
        "Bulbar3 amb ridge niuada 5×4. El RMSE OOF de DSP54 alimenta la simulació."])


def freeze():
    """Un sol model de cribratge per al projecte. Cap ID ni predicció al paquet."""
    df = pd.read_csv(PRIVATE/"vocals_wav_features.csv")
    assert df.ID.is_unique and df.ID.notna().all()
    df = df.loc[df.Category.eq("ALS") & df.Q3_Swallowing.notna()]
    cols = [c for c in df if c.startswith(("vowel_", "ddk_")) and "mpt" not in c and "n_syllables" not in c]
    assert len(cols)==54 and len(df)==102
    fitted = search(SEED).fit(df[cols],(df.Q3_Swallowing<=3).astype(int))
    (PRIVATE/"models").mkdir(exist_ok=True)
    joblib.dump(dict(model=fitted.best_estimator_,features=cols,target="Q3<=3",backend="scipy"),
                PRIVATE/"models/voice_dsp54.joblib")


def extract_id(paths):
    import parselmouth
    v = runpy.run_path("src/04_veu.py")
    feats = []
    for path in paths:
        task = path.stem.split("_")[-1]
        vowel = task.startswith("phonation")
        f = v["feats_vocal" if vowel else "feats_ddk"](parselmouth.Sound(str(path)))
        feats.append(dict(task=task,**f))
    # Com a 04_veu.py, un àudio sense prou pics deixa la columna buida.
    df = pd.DataFrame(feats).set_index("task").reindex(columns=[
        "f0_sd_st", "jitter", "shimmer", "hnr", "cpps", "temps_sonor_s",
        "ddk_rate", "ddk_cv"])
    row = {"ID":paths[0].stem.split("_")[0]}
    for k in ("f0_sd_st", "jitter", "shimmer", "hnr", "cpps", "temps_sonor_s"):
        row["v_"+k] = df[k].median()
    for k in ("ddk_rate","ddk_cv"):
        row["v_"+k] = df[k].mean()
    row["v_ddk_rate_KA"] = df.at["rhythmKA","ddk_rate"]
    return row


def praat_parallel(jobs):
    # La taula ja cachejada té el mateix ordre Excel que l'original.
    d = pd.read_csv(PRIVATE/"vocals_wav_features.csv")
    a = d[d.Category=="ALS"][["ID","Q3_Swallowing"]].copy()
    assert a.ID.is_unique and len(a)==102
    root = next(Path("data").rglob("*.wav")).parent
    paths = [sorted(root.glob(sid+"_*.wav")) for sid in a.ID]
    assert all(len(p)==8 for p in paths)
    cache = joblib.Memory(PRIVATE/"praat_cache",verbose=0)
    cached = cache.cache(extract_id)
    rows = joblib.Parallel(n_jobs=jobs,verbose=5)(joblib.delayed(cached)(p) for p in paths)
    a = a.merge(pd.DataFrame(rows),on="ID",validate="1:1")
    evaluate_praat(a, a.Q3_Swallowing)


def praat():
    path = next(Path("data").glob("*VOC-ALS*.zip"))
    cache = PRIVATE/"veu_caracteristiques.csv"
    if not cache.exists():
        with tempfile.TemporaryDirectory(dir=PRIVATE) as t:
            os.environ["TMPDIR"] = t
            runpy.run_path("src/04_veu.py")["extreu"](str(path)).to_csv(cache,index=False)
    with zipfile.ZipFile(path) as z:
        cl = pd.read_excel(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith(".xlsx")))),header=1)
    cl.columns = cl.columns.str.strip()
    cl["ID"] = cl.ID.str.strip()
    a = cl.merge(pd.read_csv(cache),on="ID",validate="1:1")
    a = a[a.Category.str.upper()=="ALS"]
    q = pd.to_numeric(a["ALSFRS-R_SwallowingSubscore"],errors="coerce")
    evaluate_praat(a,q)


def evaluate_praat(a,q):
    v = runpy.run_path("src/04_veu.py")
    y = (q.dropna().to_numpy()<=3).astype(int)
    rows = []
    for name, cols in [("Praat9",v["PROPIES"]),("Praat8",[c for c in v["PROPIES"] if c!="v_temps_sonor_s"])]:
        x = a.loc[q.notna(),cols].reset_index(drop=True)
        orig = v["cv_auc"](x,y)
        p, _ = predictions(x.to_numpy(),y,.3,10)
        r = estimate(y,p,"auc")
        assert np.isclose(orig["auc"],r["valor"])
        rows.append(dict(prova=name+" C=.3 OOF 5x10",casos=y.sum(),**r))
        p, f = predictions(x.to_numpy(),y,.3)
        rows.append(dict(prova=name+" C=.3 mitjana folds 5x5",**estimate(y,p,"auc",f)))
    report(rows,"praat",["Referència històrica 04_veu.py. Es refà l'IC sobre la mitjana d'AUC de les repeticions."])


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode",choices=["dsp","praat","praat_local","durada","freeze"])
    ap.add_argument("--jobs",type=int,default=1)
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    PRIVATE.mkdir(exist_ok=True)
    if args.mode in ("dsp","durada"):
        dsp(args.jobs,args.mode=="durada")
    elif args.mode=="freeze":
        freeze()
    elif args.mode=="praat_local":
        praat_parallel(args.jobs)
    else:
        praat()
