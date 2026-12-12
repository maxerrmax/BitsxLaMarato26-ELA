r"""
04_veu.py - Mòdul de veu (VOC-ALS): pot la veu gravada amb un mòbil detectar problemes de deglució?

1) Extreu característiques pròpies dels 1.224 àudios (Praat via parselmouth):
   - vocals /a e i o u/: variabilitat de F0 (semitons), jitter, shimmer, HNR, CPPS i temps sonor
     (mediana de les 5 vocals per persona);
   - /pa/ /ta/ /ka/ (diadococinèsia, DDK): síl·labes per segon i irregularitat (CV dels intervals),
     detectant pics a la corba d'intensitat.
2) Avalua, només en els 102 pacients d'ELA, regressió logística L2 amb CV estratificada 5x10:
   clínic (edat, sexe, inici bulbar) · veu pròpia · veu de l'excel (40 variables, 8 tasques) · clínic + veu pròpia.
   Objectius: deglució <=3 (principal), parla <=3, FVC% <50 (exploratori). I control: ELA vs sans.

VOC-ALS és transversal: serveix per a cribratge, no per predir quan arribarà la gastrostomia.

Us:
    pip install praat-parselmouth scikit-learn pandas openpyxl scipy
    python src/04_veu.py "data/07Dic2026_Synapse_VOC-ALS_bitsxLaMarató2026.zip" --out results/veu
Surt: veu_resultats.txt, veu_resultats.csv, veu_ddk_control.csv (agregats; es poden pujar)
      i data_proc/veu_caracteristiques.csv (una fila per persona; NO es puja).
"""
from __future__ import annotations

import argparse
import io
import os
import re
import warnings
import zipfile

import numpy as np
import pandas as pd
import parselmouth
from parselmouth.praat import call
from scipy.signal import find_peaks
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
VOCALS = list("AEIOU")
DDK = ["PA", "TA", "KA"]
SEED = 42


# ------------------------------------------------------------------ extracció
def feats_vocal(snd: parselmouth.Sound) -> dict:
    d = snd.get_total_duration()
    tall = min(0.5, 0.1 * d)  # treu atac i final
    s = snd.extract_part(from_time=tall, to_time=d - tall, preserve_times=False)
    pitch = s.to_pitch_ac(time_step=0.01, pitch_floor=60, pitch_ceiling=500)
    f0 = pitch.selected_array["frequency"]
    f0 = f0[f0 > 0]
    out = {"temps_sonor_s": len(f0) * 0.01}
    if len(f0) < 20:
        return out
    st = 12 * np.log2(f0 / np.median(f0))
    out["f0_sd_st"] = float(np.std(st))
    pp = call(s, "To PointProcess (periodic, cc)", 60, 500)
    out["jitter"] = call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)
    out["shimmer"] = call([s, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)
    out["hnr"] = call(s.to_harmonicity_cc(time_step=0.01, minimum_pitch=60), "Get mean", 0, 0)
    cep = call(s, "To PowerCepstrogram", 60, 0.002, 4000, 50)
    out["cpps"] = call(cep, "Get CPPS", False, 0.01, 0.001, 60, 330, 0.05, "parabolic", 0.001, 0.0, "Straight", "Robust")
    return out


def feats_ddk(snd: parselmouth.Sound) -> dict:
    inten = snd.to_intensity(minimum_pitch=100, time_step=0.005)
    y = inten.values[0]
    t = inten.xs()
    if len(y) < 20:
        return {}
    y = np.convolve(y, np.ones(5) / 5, mode="same")
    actiu = y > (np.max(y) - 25)  # zona de parla (fins a 25 dB per sota del màxim)
    pk, _ = find_peaks(np.where(actiu, y, np.min(y)), prominence=3, distance=int(0.06 / 0.005))
    if len(pk) < 4:
        return {"ddk_n": len(pk)}
    tp = t[pk]
    ints = np.diff(tp)
    return {"ddk_n": len(pk), "ddk_rate": (len(pk) - 1) / (tp[-1] - tp[0]), "ddk_cv": float(np.std(ints) / np.mean(ints))}


def extreu(zip_path: str) -> pd.DataFrame:
    z = zipfile.ZipFile(zip_path)
    files = {}
    for n in z.namelist():
        m = re.match(r"^((?:PZ|CT)\d+)_(phonation|rhythm)([A-Z]+)\.wav$", os.path.basename(n))
        if m:
            files[(m.group(1), m.group(3))] = n
    rows = {}
    for (sid, task), n in sorted(files.items()):
        with z.open(n) as fh:
            raw = fh.read()
        tmp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "veu_tmp.wav")
        with open(tmp, "wb") as fh:
            fh.write(raw)
        snd = parselmouth.Sound(tmp)
        f = feats_vocal(snd) if task in VOCALS else feats_ddk(snd)
        r = rows.setdefault(sid, {"ID": sid})
        for k, v in f.items():
            r[f"{k}_{task}"] = v
    df = pd.DataFrame(rows.values())
    # resum per persona
    for k in ("f0_sd_st", "jitter", "shimmer", "hnr", "cpps", "temps_sonor_s"):
        cols = [f"{k}_{v}" for v in VOCALS if f"{k}_{v}" in df]
        df[f"v_{k}"] = df[cols].median(axis=1)
    for k in ("ddk_rate", "ddk_cv"):
        cols = [f"{k}_{s}" for s in DDK if f"{k}_{s}" in df]
        df[f"v_{k}"] = df[cols].mean(axis=1)
    df["v_ddk_rate_KA"] = df.get("ddk_rate_KA")
    return df


PROPIES = ["v_f0_sd_st", "v_jitter", "v_shimmer", "v_hnr", "v_cpps", "v_temps_sonor_s", "v_ddk_rate", "v_ddk_cv", "v_ddk_rate_KA"]


# ------------------------------------------------------------------ avaluació
def cv_auc(X: pd.DataFrame, y: np.ndarray, n_rep: int = 10, C: float = 0.3, B: int = 2000) -> dict:
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_rep, random_state=SEED)
    pred = np.zeros((n_rep, len(y)))
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=2000))
        m.fit(X.iloc[tr], y[tr])
        pred[i // 5, te] = m.predict_proba(X.iloc[te])[:, 1]
    auc_rep = [roc_auc_score(y, p) for p in pred]
    p = pred.mean(axis=0)
    rng = np.random.default_rng(SEED)
    boot = []
    for _ in range(B):
        idx = rng.integers(0, len(y), len(y))
        if 0 < y[idx].sum() < len(idx):
            boot.append(roc_auc_score(y[idx], p[idx]))
    return {"auc": float(np.mean(auc_rep)), "ic_lo": float(np.percentile(boot, 2.5)), "ic_hi": float(np.percentile(boot, 97.5)),
            "sd_repeticions": float(np.std(auc_rep)), "n": int(len(y)), "casos": int(y.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--out", default="results/veu")
    ap.add_argument("--feats-out", default="data_proc/veu_caracteristiques.csv")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.dirname(a.feats_out) or ".", exist_ok=True)

    z = zipfile.ZipFile(a.zip)
    xl = [n for n in z.namelist() if n.endswith(".xlsx")][0]
    cl = pd.read_excel(io.BytesIO(z.read(xl)), header=1)
    cl.columns = [str(c).strip() for c in cl.columns]
    cl["ID"] = cl["ID"].astype(str).str.strip()

    print("Extraient característiques dels àudios...", flush=True)
    fv = extreu(a.zip)
    fv.to_csv(a.feats_out, index=False)
    d = cl.merge(fv, on="ID", how="inner")
    num = lambda c: pd.to_numeric(d[c], errors="coerce")  # noqa: E731
    d["edat"] = num("Age (years)")
    d["home"] = d["Sex"].astype(str).str.upper().str.startswith("M").astype(float)
    d["inici_bulbar"] = d["OnsetRegion"].astype(str).str.lower().str.contains("bulb").astype(float)
    d["ela"] = (d["Category"].astype(str).str.upper() == "ALS").astype(int)
    excel = [f"{m}_{t}" for t in VOCALS + DDK for m in ("meanF0Hz", "stdevF0Hz", "HNR", "localJitter", "localShimmer")]
    for c in excel:
        d[c] = num(c)

    # control de la detecció de síl·labes
    ctl = d.groupby("ela")[["v_ddk_rate", "v_ddk_cv", "v_temps_sonor_s"]].median().rename(index={0: "sans", 1: "ELA"})
    ctl.to_csv(os.path.join(a.out, "veu_ddk_control.csv"))

    als = d[d["ela"] == 1].reset_index(drop=True)
    objectius = {
        "deglucio<=3": (pd.to_numeric(als["ALSFRS-R_SwallowingSubscore"], errors="coerce") <= 3),
        "parla<=3": (pd.to_numeric(als["ALSFRS-R_SpeechSubscore"], errors="coerce") <= 3),
        "FVC%<50 (exploratori)": (pd.to_numeric(als["FVC%"], errors="coerce") < 50),
    }
    conjunts = {
        "clinic (edat, sexe, inici)": ["edat", "home", "inici_bulbar"],
        "veu propia (9)": PROPIES,
        "veu excel (40)": excel,
        "clinic + veu propia": ["edat", "home", "inici_bulbar"] + PROPIES,
        # sensibilitat: el temps de fonació és pràcticament la durada de la gravació (rho 0,99)
        "veu sense temps de fonació (8)": [c for c in PROPIES if c != "v_temps_sonor_s"],
        "només diadococinèsia (3)": ["v_ddk_rate", "v_ddk_cv", "v_ddk_rate_KA"],
    }
    files = []
    for nom_o, yb in objectius.items():
        ok = yb.notna() & pd.to_numeric(als["ALSFRS-R_SwallowingSubscore"], errors="coerce").notna()
        y = yb[ok].astype(int).to_numpy()
        for nom_c, cols in conjunts.items():
            r = cv_auc(als.loc[ok, cols].reset_index(drop=True), y)
            files.append({"objectiu": nom_o, "conjunt": nom_c, **r})
    y_all = d["ela"].to_numpy()
    for nom_c in ("veu propia (9)", "veu excel (40)"):
        files.append({"objectiu": "ELA vs sans (control)", "conjunt": nom_c, **cv_auc(d[conjunts[nom_c]], y_all)})
    res = pd.DataFrame(files)
    res.to_csv(os.path.join(a.out, "veu_resultats.csv"), index=False)

    # correlacions univariants (Spearman) de les característiques pròpies amb la deglució
    from scipy.stats import spearmanr
    sw = pd.to_numeric(als["ALSFRS-R_SwallowingSubscore"], errors="coerce")
    cor = []
    for c in PROPIES:
        m = als[c].notna() & sw.notna()
        rho, p = spearmanr(als.loc[m, c], sw[m])
        cor.append({"caracteristica": c, "rho_deglucio": rho, "p": p, "n": int(m.sum())})
    cor = pd.DataFrame(cor)

    with open(os.path.join(a.out, "veu_resultats.txt"), "w", encoding="utf-8") as fh:
        fh.write("=== MÒDUL DE VEU (VOC-ALS) ===\n")
        fh.write(f"Persones amb àudio i fitxa: {len(d)} ({int(d.ela.sum())} ELA, {int((1 - d.ela).sum())} sans)\n\n")
        fh.write("Control de la detecció (medianes): síl·labes/s, irregularitat, temps sonor de les vocals\n")
        fh.write(ctl.round(3).to_string() + "\n\n")
        fh.write("AUC (CV estratificada 5x10, només ELA llevat del control; IC95% bootstrap de la predicció mitjana)\n")
        fh.write(res.round(3).to_string(index=False) + "\n\n")
        fh.write("Correlació de Spearman amb l'ítem de deglució (ELA)\n")
        fh.write(cor.round(4).to_string(index=False) + "\n")
    print(open(os.path.join(a.out, "veu_resultats.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
