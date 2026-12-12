"""Resumeix la validació aparellada i la compara amb el model clínic XGB."""
import numpy as np
import pandas as pd
from experiments.exp6_data import CACHE, OUT
from experiments.exp5_intervals import auc_samples
from experiments.exp4_joint import evaluate

MODELS = ['clinical','states','grud','multitask']


def compare(target, metrics, reps=2000):
    d = pd.read_pickle(CACHE/(target+'.pkl'))
    ref = pd.read_csv(OUT.parent/'exp4_joint'/'audit'/(target+'.tsv'),sep='\t')
    ref = ref[ref.model=='clinical'].set_index('fold')
    rng = np.random.default_rng(42)
    paired, rows = [], []
    for fold in range(5):
        v = d[d.fold==fold]
        ids, idx = np.unique(v.subject_id, return_inverse=True)
        weights = rng.multinomial(len(ids),np.full(len(ids),1/len(ids)),size=reps)
        keep = (v.causa.isin([1,2]) & (v['T']<=12)).to_numpy()
        yy = v.causa.to_numpy()[keep]==2
        w = weights[:,idx[keep]]
        scores = []
        for name in MODELS:
            p = np.load(CACHE/f'{target}_{fold}_{name}.npy')
            assert len(p)==len(v) and np.min(p)>=0
            m = evaluate(v,p)
            saved = metrics.loc[(target,fold,name)]
            for k in ('order_auc','auc_nut_6','auc_resp_6','ece_nut_6','ece_resp_6'):
                np.testing.assert_allclose(m[k], saved[k])
                if name=='clinical':
                    np.testing.assert_allclose(m[k],ref.loc[fold,k],atol=1e-6)
            score = p[keep,11,2]/p[keep,11,1:3].sum(1)
            scores.append(auc_samples(yy,score,w))
            bul = v.inici_bulbar.eq(1).to_numpy()
            sub = evaluate(v[bul],p[bul])
            rows.append(dict(target=target,fold=fold,model=name,**m,
                             bulbar_auc=sub['auc_nut_6'],bulbar_order=sub['order_auc']))
        paired.append(np.array(scores)-scores[0])
    detail = pd.DataFrame(rows)
    cols = ['auc_nut_6','auc_resp_6','order_auc','ece_nut_6','ece_resp_6','bulbar_auc','bulbar_order']
    mean = detail.groupby('model')[cols].mean().loc[MODELS]
    mean['delta'] = mean.order_auc - mean.loc['clinical','order_auc']
    mean['lo'],mean['hi'] = np.quantile(np.mean(paired,axis=0),[.025,.975],axis=1)
    mean['target'] = target
    return mean,detail


if __name__ == '__main__':
    metrics = pd.concat([pd.read_csv(OUT/(f+'.tsv'),sep='\t') for f in ('states','neural')])
    metrics = metrics.set_index(['target','fold','model'],verify_integrity=True)
    results = [compare(t,metrics) for t in ('joint_nec','joint_proc')]
    summary = pd.concat([s for s,_ in results])
    summary.to_csv(OUT/'summary.tsv',sep='\t',index_label='model')
    pd.concat([v for _,v in results]).to_csv(OUT/'folds.tsv',sep='\t',index=False)
    print(summary.round(5).to_string())
