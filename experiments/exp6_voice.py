"""Experiment transversal de veu. Cada participant aporta un vector de variables."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.fft import rfft, dct
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold, cross_val_predict

OUT = Path('results/experiments/exp6')


def acoustic(path):
    sr, samples = wavfile.read(path)
    assert sr == 8000 and samples.ndim == 1
    x = samples.astype('f') / 32768
    frames = np.lib.stride_tricks.sliding_window_view(x, 256)[::80]
    power = np.abs(rfft(frames*np.hanning(256), axis=1))**2
    energy = power.sum(axis=1)
    active = energy > max(1e-8, np.percentile(energy, 95)*.01)
    assert active.any()
    bands = power[active,1:].reshape(active.sum(), 16, 8).sum(axis=2)
    cep = dct(np.log(bands + 1e-8), norm='ortho', axis=1)[:,1:10]
    return np.r_[cep.mean(0), cep.std(0), active.mean(), np.abs(np.diff(active.astype(float))).mean(),
                 np.log(energy[active]+1e-8).std(), len(x)/sr]


def main():
    raw = pd.read_excel('data/VOC-ALS.xlsx',sheet_name='VOC-ALS_Data',header=1).set_index('ID')
    records = {}
    files = sorted(Path('data/ELA').glob('*/**/*.wav'))
    for path in files:
        sid, task = path.stem.split('_')
        assert task not in records.setdefault(sid,{})
        records[sid][task] = acoustic(path)
    assert raw.index.is_unique and set(raw.index)==set(records)
    tasks = sorted(next(iter(records.values())))
    assert len(tasks)==8 and all(sorted(v)==tasks for v in records.values())
    als = raw.loc[raw.Category.eq('ALS')].dropna(subset=['ALSFRS-R_SwallowingSubscore'])
    y = (als['ALSFRS-R_SwallowingSubscore'].to_numpy() <= 2).astype(int)
    z = np.array([[records[s][task] for task in tasks] for s in als.index])
    age_sex = np.c_[als['Age (years)'].astype(float), als.Sex.eq('M')]
    pooled = np.concatenate([z[:,:5].mean(1), z[:,5:].mean(1)], axis=1)
    xs = {'age_sex':age_sex, 'wav_pooled':pooled, 'wav_tasks':z.reshape(len(y),-1),
          'wav_clinical':np.c_[pooled, age_sex]}
    rows = []
    for repeat in range(10):
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42+repeat)
        for name, x in xs.items():
            clf = make_pipeline(StandardScaler(), LogisticRegression(alpha=100., max_iter=500))
            p = cross_val_predict(clf, x, y, cv=cv, method='predict_proba')[:,1]
            rows.append(dict(model=name, repeat=repeat, participants=len(y), positives=y.sum(),
                             auc=roc_auc_score(y,p), ap=average_precision_score(y,p),
                             brier=brier_score_loss(y,p)))
    report = pd.DataFrame(rows)
    print(len(files), len(records), len(y), y.sum(), report.groupby('model')[['auc','ap','brier']].agg(['mean','std']))
    report.to_csv(OUT/'voice.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main()
