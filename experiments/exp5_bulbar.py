"""Anàlisi de sensibilitat per inici bulbar amb les particions d’entrenament."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from experiments.exp4_joint import joint_landmarks, add_history, evaluate
from src import features_pipeline as fp
from src.train_final import make_xgb_joint

OUT = Path('results/experiments/exp5_bulbar')
DROP = {'branca_activa', 'riluzole', 'el_escorial_def', 'retard_diag', 'bmi',
        'bmi_canvi_pct', 'mesos_estudi', 'n_visites'}
BASE = [c for c in fp.FEATURE_SETS['v5_full'] if c not in DROP]


def predict(train, valid, extra):
    x, y = fp.expandeix(train, BASE + extra)
    bul = x.inici_bulbar.eq(1).to_numpy()
    models = {
        'clinical': make_xgb_joint(4),
        'specialist': make_xgb_joint(4).set_params(max_depth=3, min_child_weight=15, n_estimators=150),
        'weighted': make_xgb_joint(4),
        'linear': make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
                                StandardScaler(), LogisticRegression(C=.01, max_iter=500)),
    }
    preds = {}
    for name, model in models.items():
        cols = BASE if name in ('clinical', 'specialist') else BASE + extra
        sel = bul if name == 'specialist' else np.ones(len(x), dtype=bool)
        kwargs = {'sample_weight': np.where(bul, 3., 1.)} if name == 'weighted' else {}
        model.fit(x.loc[sel, cols+['mes']], y[sel], **kwargs)
        preds[name] = fp.cif(model, valid, cols, n_classes=4)
    for name in sorted(models.keys() - {'clinical'}):
        preds['mix_'+name] = (preds[name]+preds['clinical'])/2
    return preds


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    bundle = fp.load_split_bundle('data_proc/pilot/data_proc/train')
    for target in ['joint_nec', 'joint_proc']:
        df, extra = add_history(joint_landmarks(bundle, target))
        rows, scores, orders = [], [], []
        for fold in range(5):
            train = df[df.fold != fold]
            valid = df[(df.fold == fold) & (df.inici_bulbar == 1)]
            assert set(df.fold) == set(range(5)) and not set(train.subject_id) & set(valid.subject_id)
            scores_fold = valid[['subject_id','fold','T','causa']].copy()
            order_fold = scores_fold.copy()
            for model, p in predict(train, valid, extra).items():
                metrics = evaluate(valid, p)
                for k, label in [(1, 'nut'), (2, 'resp')]:
                    _, metrics['pred_'+label], metrics['obs_'+label] = fp.calib_ece_aj(p[:, 5, k], valid, k, 6)
                rows.append(dict(fold=fold, model=model, patients=valid.subject_id.nunique(),
                                 visits=len(valid), **metrics))
                scores_fold[model] = p[:, 5, 1]
                if model in ('clinical', 'specialist', 'mix_specialist'):
                    order_fold[model] = p[:, 11, 2] / (p[:, 11, 1] + p[:, 11, 2])
            orders.append(order_fold)
            scores.append(scores_fold)
            report = pd.DataFrame(rows)
            print(target, fold, report.iloc[-7:][['model','auc_nut_6','ece_nut_6','order_auc']], flush=True)
            report.to_csv(OUT / (target+'.tsv'), sep='\t', index=False)
        pd.concat(orders).to_csv('data_proc/pilot/'+target+'_order.csv', index=False)
        pd.concat(scores).to_csv('data_proc/pilot/'+target+'_oof.csv', index=False)


if __name__ == '__main__':
    main()
