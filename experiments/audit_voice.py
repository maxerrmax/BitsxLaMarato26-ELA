"""Validació creuada imbricada per participant i auditoria per permutacions del model de l’aplicació basat només en WAV."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src import voice_features as vf

DEST = Path('data_proc/models/app')


def select(x, y):
    cv = list(StratifiedKFold(3, shuffle=True, random_state=21).split(x,y))
    def fit(alpha):
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(),
                             LogisticRegression(alpha=alpha, max_iter=500))
    def score(alpha):
        p = np.zeros(len(y))
        for tr, va in cv:
            p[va] = fit(alpha).fit(x[tr],y[tr]).predict_proba(x[va])[:,1]
        return brier_score_loss(y,p)
    return fit(min([10.,100.,1000.],key=score)).fit(x,y)


def nested(x, y):
    p = np.zeros(len(y))
    for tr, va in StratifiedKFold(5,shuffle=True,random_state=42).split(x,y):
        p[va] = select(x[tr],y[tr]).predict_proba(x[va])[:,1]
    return p


def permutation(x,y,seed):
    shuffled = np.random.default_rng(seed).permutation(y)
    return roc_auc_score(shuffled,nested(x,shuffled))


def main():
    directory, = Path('data/ELA').glob('*VOC-ALS*')
    data, _, cols = vf.build_vocals_dataset(directory,n_jobs=3)
    assert data.ID.is_unique and {p.stem for p in directory.glob('*.wav')} == {
        f'{sid}_{task}' for sid in data.ID for task in vf.VOWEL_TASKS+vf.DDK_TASKS}
    data = data.loc[data.Category.eq('ALS') & data.Q3_Swallowing.notna()]
    cols = [c for c in cols if c.startswith(('ddk_', 'vowel_'))]
    x = data[cols].to_numpy(float)
    y = (data.Q3_Swallowing <= 2).to_numpy(int)
    print(x.shape,y.sum(),flush=True)
    p = nested(x,y)
    score = roc_auc_score(y,p)
    null = joblib.Parallel(n_jobs=3)(joblib.delayed(permutation)(x,y,s) for s in range(100))
    result = dict(n=len(y),positive=y.sum(),features=len(cols),auc=score,
                  ap=average_precision_score(y,p),brier=brier_score_loss(y,p),
                  permutations=len(null),p=(1+sum(v>=score for v in null))/(1+len(null)))
    print(result,flush=True)
    DEST.mkdir(parents=True,exist_ok=True)
    joblib.dump(dict(model=select(x,y),cols=cols,librosa=vf._HAS_LIBROSA),DEST/'voice.joblib')
    Path('results/audit').mkdir(exist_ok=True,parents=True)
    pd.DataFrame([result]).to_csv('results/audit/voice.tsv',sep='\t',index=False)


if __name__ == '__main__':
    main()
