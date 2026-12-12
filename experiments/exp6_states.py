"""Referència mensual del primer esdeveniment i model de Markov de cinc estats."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.state_inference import propagate, predict_states
from experiments.exp6_data import CACHE, OUT, fp
from experiments.exp4_joint import evaluate
from experiments.exp5_bulbar import BASE, make_xgb_joint


def fit_states(train, features=BASE, params=None):
    # Com a màxim una transició mensual. Els estats de doble esdeveniment i mort són absorbents.
    x, y = fp.expandeix(train, features)
    x['state'] = 0
    start = np.ceil(train['T'].to_numpy())
    finish = np.ceil(train.after.to_numpy())
    month = np.arange(1,13)
    i, j = np.nonzero((month > start[:,None]) & (month <= finish[:,None]))
    extra = train.iloc[i][features].reset_index(drop=True)
    extra['mes'] = j+1
    extra['state'] = train.causa.to_numpy()[i]
    labels = np.where(j+1 == finish[i], train['next'].to_numpy()[i], 0)
    return make_xgb_joint(4).set_params(**(params or {})).fit(pd.concat([x,extra],ignore_index=True), np.r_[y,labels])


def both_metrics(v, p, gap, train):
    # Primer esdeveniment seguit del segon o absència confirmada als dotze mesos.
    event = v['next'].isin([1,2]) & (v.after<=12)
    negative = (v['T']>12) | (v.causa==3) | (v.after>12) | (v['next']==3)
    known = event | negative
    train_both = train['next'].isin([1,2]) & (train.after<=12)
    baseline = (train.after-train['T'])[train_both].median()
    observed = (v.after-v['T'])[event].to_numpy()
    return dict(gap_mae=np.mean(abs(observed-gap[event])),
                median_mae=np.mean(abs(observed-baseline)), gap_mean=gap[event].mean(),
                observed_mean=observed.mean(), both_n=int(known.sum()), both_cases=int(event.sum()),
                both_auc=roc_auc_score(event[known], p[known,11]))


def main():
    rows = []
    for target in ['joint_nec','joint_proc']:
        d = pd.read_pickle(CACHE/(target+'.pkl'))
        for fold in range(5):
            tr, va = d[d.fold!=fold], d[d.fold==fold]
            assert not set(tr.subject_id) & set(va.subject_id)
            x, y = fp.expandeix(tr,BASE)
            reference = make_xgb_joint(4).fit(x,y)
            base = fp.cif(reference, va, BASE, n_classes=4)
            multi, both, gap = predict_states(fit_states(tr),va,BASE)
            for name, pred in [('clinical',base), ('states',multi)]:
                np.save(CACHE/f'{target}_{fold}_{name}.npy',pred)
                row = dict(target=target,fold=fold,model=name,**evaluate(va,pred))
                if name=='states':
                    row.update(both_metrics(va,both,gap,tr))
                rows.append(row)
                print(target,fold,name,row['order_auc'],row.get('both_auc'),flush=True)
            pd.DataFrame(rows).to_csv(OUT/'states.tsv', sep='\t',index=False)


if __name__ == '__main__':
    main()
