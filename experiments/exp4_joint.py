"""Pilot de riscos competitius. Executar des de l'arrel amb python -m experiments.exp4_joint."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src import features_pipeline as fp
from src.train_final import make_xgb_joint


def add_history(df):
    # Canvis entre landmarks disponibles, sense consultar visites posteriors.
    df = df.sort_values(['subject_id', 'L']).reset_index(drop=True)
    by = df.groupby('subject_id')
    elapsed = by.L.diff()
    extra = []
    for col in ['Q1_Speech', 'Q2_Salivation', 'Q3_Swallowing', 'disp',
                'R_2_Orthopnea', 'bulbar3', 'vc_pct', 'pes_canvi_pct']:
        name = 'recent_' + col
        df[name] = by[col].diff() * fp.MES / elapsed
        extra.append(name)
    return df, extra


def evaluate(df, pred):
    assert np.isfinite(pred).all() and (pred.sum(axis=2) <= 1.000001).all()
    assert (np.diff(pred, axis=1) >= -1e-8).all()
    out = {}
    for h in (3, 6, 12):
        for k, label in enumerate(['nut', 'resp', 'death'], 1):
            p = pred[:, h-1, k]
            out[f'auc_{label}_{h}'] = fp.auc_t(p, df, k, h)[0]
            out[f'ece_{label}_{h}'] = fp.calib_ece_aj(p, df, k, h)[0]
    mask = df.causa.isin([1, 2]) & (df['T'] <= 12)
    p = pred[mask.to_numpy(), 11]
    out['n_order'] = int(mask.sum())
    out['order_auc'] = roc_auc_score(df.loc[mask, 'causa'] == 2, p[:, 2] / (p[:, 1]+p[:, 2]))
    return out


def run(df, fold, jobs, calibrate=False, audit=False):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    df, extra = add_history(df)
    tr, va = df[df.fold != fold], df[df.fold == fold]
    assert set(df.fold) == set(range(5)) and not set(tr.subject_id) & set(va.subject_id)
    scoring = va
    if calibrate:
        inner = (fold + 1) % 5
        cal, tr = tr[tr.fold == inner], tr[tr.fold != inner]
        assert not set(tr.subject_id) & set(cal.subject_id)
        scoring = pd.concat([cal, va], ignore_index=True)
    # Camps agregats per pacient sense filtre temporal a la versió original.
    excluded = {'branca_activa', 'riluzole', 'el_escorial_def', 'retard_diag', 'bmi', 'bmi_canvi_pct'}
    if audit or calibrate:
        excluded.update({'mesos_estudi', 'n_visites'})
    base = [c for c in fp.FEATURE_SETS['v5_full'] if c not in excluded]
    X, y = fp.expandeix(tr, base + extra)
    models = {
        'xgb': make_xgb_joint(jobs),
        'lgb_history': LGBMClassifier(n_estimators=140, num_leaves=12, min_child_samples=250,
                                     learning_rate=.055, reg_lambda=10, random_state=fp.SEED,
                                     n_jobs=jobs, verbosity=-1),
        'cat_history': CatBoostClassifier(iterations=180, depth=5, learning_rate=.12,
                                           l2_leaf_reg=6, random_seed=fp.SEED, thread_count=jobs,
                                           verbose=False, allow_writing_files=False),
    }
    if audit:
        q3 = {'Q3_Swallowing', 'bulbar3', 'pend_Q3', 'pend_bulbar', 'pend_bulbar_90d',
              'accel_bulbar', 'bulbar_ratio', 'dfs_inici'}
        variants = {'clinical': base, 'no_q3': [c for c in base if c not in q3],
                    'core5': ['edat', 'Q1_Speech', 'Q2_Salivation', 'vc_pct', 'pes_canvi_pct']}
        models = {k: make_xgb_joint(jobs) for k in variants}
    preds = {}
    for name, model in models.items():
        start = perf_counter()
        cols = base if name == 'xgb' else base + extra
        if audit:
            cols = variants[name]
        model.fit(X[cols + ['mes']], y)
        preds[name] = fp.cif(model, scoring, cols, n_classes=4)
        print(name, round(perf_counter()-start, 1), 's', flush=True)
    if calibrate:
        from experiments.joint_calibration import combine
        adjusted, weights = combine(cal, preds)
        print('Weights', weights, flush=True)
        preds = {k: v[len(cal):] for k, v in preds.items()}
    if not audit:
        preds['blend'] = np.mean(list(preds.values()), axis=0)
    if calibrate:
        preds['calibrated'] = adjusted
    for name, pred in preds.items():
        sub = {}
        for label, code in [('bulbar', 1), ('nonbulbar', 0)]:
            sel = va.inici_bulbar == code
            group = va.loc[sel]
            p = pred[sel.to_numpy(), 5, 1]
            sub[label+'_patients'] = group.subject_id.nunique()
            sub[label+'_auc'] = fp.auc_t(p, group, 1, 6)[0]
            sub[label+'_ece'], sub[label+'_pred'], sub[label+'_obs'] = fp.calib_ece_aj(p, group, 1, 6)
        yield dict(fold=fold, **sub, model=name, patients=va.subject_id.nunique(), visits=len(va),
                   **evaluate(va, pred))


def joint_landmarks(bundle, target):
    df = fp.build_landmarks(bundle, target)
    # Excloure visites sense seguiment conjunt i intervals d'ordre ambigu.
    pac = bundle['pac']
    a, b = fp.JOINT_TARGETS[target]
    lo1, hi1 = pac[a+'_tlo'], pac[a+'_thi']
    if target == 'joint_proc':
        ae = pd.Series(bundle['t_ae_gastro']).reindex(pac.index)
        exact = (ae > pac.t0) & ((ae < hi1) | ((pac[a+'_estat'] == 'cap') & (ae <= pac.t_ult_alsfrs)))
        lo1, hi1 = lo1.mask(exact, ae), hi1.mask(exact, ae)
    lo2, hi2 = pac[b+'_tlo'], pac[b+'_thi']
    end = pac[[a+'_tult', b+'_tult']].min(axis=1, skipna=False)
    # Mort registrada fins a un interval de landmark després del seguiment comú.
    death = pac.Td.between(end, end + fp.SEP_LANDMARK)
    end = end.mask(death, pac.Td)
    overlap = (lo1 < hi2) & (lo2 < hi1)
    end = end.mask(overlap, pd.concat([lo1, lo2], axis=1).min(axis=1))
    remaining = (df.subject_id.map(end) - df.L) / fp.MES
    cens = (df['T'] > remaining) | (df.causa == 0)
    df.loc[cens, 'causa'] = 0
    df.loc[cens, 'T'] = remaining[cens]
    df = df.loc[remaining > 0].copy()
    print('Intervals solapats', int(overlap.sum()), 'visites per causa', df.causa.value_counts().to_dict(), flush=True)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--targets', nargs='+', choices=list(fp.JOINT_TARGETS),
                        default=list(fp.JOINT_TARGETS))
    parser.add_argument('--root', type=Path, default=Path('data_proc/pilot/data_proc'))
    parser.add_argument('--folds', nargs='+', type=int, default=[0], choices=range(5))
    parser.add_argument('--jobs', type=int, default=3)
    parser.add_argument('--out', type=Path, default=Path('results/experiments/exp4_joint'))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--calibrate', action='store_true')
    modes.add_argument('--audit', action='store_true')
    args = parser.parse_args()
    if args.calibrate:
        args.out = args.out / 'calibrated'
    if args.audit:
        args.out = args.out / 'audit'
    args.out.mkdir(exist_ok=True, parents=True)
    bundle = fp.load_split_bundle(str(args.root / 'train'))
    for target in args.targets:
        rows = []
        df = joint_landmarks(bundle, target)
        for fold in args.folds:
            print(target, fold, flush=True)
            rows.extend(dict(target=target, **r) for r in run(df, fold, args.jobs, args.calibrate, args.audit))
            report = pd.DataFrame(rows)
            report.to_csv(args.out / f'{target}.tsv', sep='\t', index=False)
            print(report[report.fold == fold][['model','auc_nut_6','auc_resp_6','ece_nut_6','ece_resp_6','order_auc']], flush=True)


if __name__ == '__main__':
    main()
