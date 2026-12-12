"""Remostreig aparellat per pacient de la diferència mitjana d’AUC entre particions, condicionat als models ajustats."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path('results/experiments/exp5_bulbar')


def auc_samples(y, score, weights):
    # Cada columna de weights és una visita. Els empats compten mig punt.
    order = np.argsort(score)
    cuts = np.r_[0, np.flatnonzero(np.diff(score[order]))+1]
    w = weights[:, order]
    pos = np.add.reduceat(w * y[order], cuts, axis=1)
    neg = np.add.reduceat(w * ~y[order], cuts, axis=1)
    pairs = pos.sum(axis=1) * neg.sum(axis=1)
    wins = (pos * (neg.cumsum(axis=1) - .5 * neg)).sum(axis=1)
    return np.divide(wins, pairs, out=np.full(len(pairs), np.nan), where=pairs > 0)


def summarize(target, reps=2000, order=False):
    suffix = "_order.csv" if order else "_oof.csv"
    d = pd.read_csv('data_proc/pilot/'+target+suffix, float_precision='round_trip')
    ref = pd.read_csv('results/experiments/exp4_joint/audit/'+target+'.tsv', sep='\t')
    ref = ref[ref.model == 'clinical'].sort_values('fold')
    metrics = pd.read_csv(OUT / (target+'.tsv'), sep='\t')
    assert set(d.fold) == set(range(5)) and d.groupby('subject_id').fold.nunique().max() == 1
    assert not metrics.duplicated(['fold','model']).any()
    names = d.columns[4:]
    rng = np.random.default_rng(42)
    samples = []
    for fold, g in d.groupby('fold'):
        ids, idx = np.unique(g.subject_id, return_inverse=True)
        weights = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=reps)
        weights = np.vstack([np.ones(len(ids), dtype=int), weights])
        case = ((g.causa == 1) & (g['T'] <= 6)).to_numpy()
        keep = case | (g['T'] > 6).to_numpy()
        if order:
            keep = (g.causa.isin([1, 2]) & (g['T'] <= 12)).to_numpy()
            case = (g.causa == 2).to_numpy()
        w = weights[:, idx[keep]]
        a = np.stack([auc_samples(case[keep], g[name].to_numpy()[keep], w) for name in names])
        actual = metrics[metrics.fold == fold].set_index('model').loc[names, 'order_auc' if order else 'auc_nut_6']
        np.testing.assert_allclose(a[:, 0], actual, atol=1e-8)
        if not order:
            np.testing.assert_allclose(a[0, 0], ref.iloc[fold].bulbar_auc, atol=1e-6)
        samples.append(a-a[0])
    delta = np.mean(samples, axis=0)
    lo, hi = np.nanquantile(delta[:, 1:], [.025, .975], axis=1)
    mean = metrics.groupby('model')[['auc_nut_6','ece_nut_6','auc_resp_6','ece_resp_6','order_auc']].mean()
    return mean.loc[names].assign(target=target, delta=delta[:, 0], low=lo, high=hi,
                                  folds_improved=(np.array(samples)[:, :, 0] > 0).sum(axis=0))


if __name__ == '__main__':
    report = pd.concat([summarize(t) for t in ['joint_nec','joint_proc']])
    report.to_csv(OUT / 'summary.tsv', sep='\t', index_label='model')
    print(report.round(5).to_string())
    order = pd.concat([summarize(t, order=True) for t in ['joint_nec','joint_proc']])
    order.to_csv(OUT / 'order.tsv', sep='\t', index_label='model')
    print(order.round(5).to_string())
