"""Reajust privat dels dos models Q3 ≤ 2 amb la memòria cau SciPy local."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from experiments.audio_compare import select
from experiments.audio_stress import ROOT, TASKS, extract, vf
from experiments.audit_voice import DEST


def main():
    assert not vf._HAS_LIBROSA
    data = pd.read_csv("data_proc/vocals_wav_features.csv")
    als = data.loc[data.Category.eq("ALS") & data.Q3_Swallowing.notna()]
    assert len(als) == 102 and als.ID.is_unique
    root = next(Path("data").rglob("*_phonationA.wav")).parent
    paths = [root/f"{sid}_{task}.wav" for sid in als.ID for task in TASKS]
    assert all(p.is_file() for p in paths)
    ROOT.mkdir(exist_ok=True, parents=True)
    DEST.mkdir(exist_ok=True, parents=True)
    cols = list(als.filter(regex="^(vowel_|ddk_)"))
    assert len(cols)==59
    clean = als[["ID", *cols]]
    clean.to_pickle(ROOT/"V0_clean.pkl")
    augmented = ROOT/"V0_augment.pkl"
    if not augmented.exists():
        rows = joblib.Parallel(n_jobs=3)(joblib.delayed(extract)(p,"augment","V0") for p in paths)
        vf._aggregate_participant_features(pd.DataFrame(rows))[0].to_pickle(augmented)
    aug = pd.read_pickle(augmented)
    assert list(aug.ID)==list(als.ID)
    x = clean[cols].to_numpy(float)
    y = (als.Q3_Swallowing<=2).to_numpy(int)
    rows = []
    for name, copy in [("voice",None),("voice_aug",aug[cols].to_numpy(float))]:
        p = np.zeros(len(y))
        for tr,va in StratifiedKFold(5,shuffle=True,random_state=42).split(x,y):
            p[va] = select(x,y,tr,copy).predict_proba(x[va])[:,1]
        rows.append(dict(model=name,n=len(y),cases=y.sum(),auc=roc_auc_score(y,p)))
        model = select(x,y,np.arange(len(y)),copy)
        joblib.dump(dict(model=model,cols=cols,librosa=False),DEST/(name+".joblib"))
    pd.DataFrame(rows).to_csv("results/audit/voice_local.tsv",sep="\t",index=False)
    print(rows)


if __name__=="__main__":
    main()
