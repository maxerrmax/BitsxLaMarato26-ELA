"""Cinc particions externes per participant. Les còpies augmentades segueixen l’original a l’entrenament intern."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from experiments.audio_stress import ROOT, OUT, vf, Path
from experiments.exp5_intervals import auc_samples

SCENES = ('clean','room','band')


def fit(x, y, ids, aug, alpha):
    a,b = x[ids],y[ids]
    if aug is not None:
        a,b = np.vstack([a,aug[ids]]),np.tile(b,2)
    return make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),
                         LogisticRegression(alpha=alpha,max_iter=500)).fit(a,b)


def select(x,y,ids,aug):
    splits = list(StratifiedKFold(3,shuffle=True,random_state=21).split(ids,y[ids]))
    def score(alpha):
        pred = np.zeros(len(ids))
        for tr,va in splits:
            model = fit(x,y,ids[tr],aug,alpha)
            pred[va] = model.predict_proba(x[ids[va]])[:,1]
        return brier_score_loss(y[ids],pred)
    return fit(x,y,ids,aug,min([10.,100.,1000.],key=score))


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    directory, = Path('data/ELA').glob('*VOC-ALS*')
    raw,_ = vf._load_vocals_excel(directory/'VOC-ALS.xlsx')
    als = raw.loc[raw.Category.eq('ALS') & raw.Q3_Swallowing.notna()]
    y = (als.Q3_Swallowing<=2).to_numpy(int)
    splits = list(StratifiedKFold(5,shuffle=True,random_state=42).split(als,y))
    weights = np.random.default_rng(42).multinomial(len(y),np.full(len(y),1/len(y)),2000)
    rows, reference = [], {}
    for mode in ('V0','V5','V1','V2','V3','V4','V6','V0_bandmatch'):
        source = 'V0' if mode in ('V5','V0_bandmatch') else mode
        def read(scene):
            variant = 'V4' if mode=='V0_bandmatch' and scene=='band' else source
            df = pd.read_pickle(ROOT/f'{variant}_{scene}.pkl')
            assert df.ID.is_unique and list(df.ID)==list(als.ID)
            return df.drop(columns='ID').to_numpy(float)
        scenes = SCENES + (('phone','phone_matched') if mode in ('V0','V5') else ())
        data = {s:read(s) for s in scenes}
        aug = read('augment') if mode in ('V5','V6') else None
        pred = {s:np.zeros(len(y)) for s in scenes}
        for tr,va in splits:
            assert not set(als.ID.iloc[tr]) & set(als.ID.iloc[va])
            model = select(data['clean'],y,tr,aug)
            for s in scenes:
                pred[s][va] = model.predict_proba(data[s][va])[:,1]
        for s,p in pred.items():
            samples = auc_samples(y.astype(bool),p,weights)
            reference.setdefault(s,samples)
            lo,hi = np.nanquantile(samples-reference[s],[.025,.975])
            score = roc_auc_score(y,p)
            if mode=='V0' and s=='clean':
                np.testing.assert_allclose(score,.8075396825396824)
            rows.append(dict(mode=mode,scene=s,auc=score,ap=average_precision_score(y,p),
                             brier=brier_score_loss(y,p),lo_delta=lo,hi_delta=hi))
        print(mode,[round(r['auc'],4) for r in rows[-len(scenes):]],flush=True)
        pd.DataFrame(rows).to_csv(OUT/'comparison.tsv',sep='\t',index=False)


if __name__=='__main__':
    main()
