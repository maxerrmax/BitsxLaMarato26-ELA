"""Comparació aparellada de les estratègies a la cohort de la demostració."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit
from exploracio_bulbar.codi.bulbar_demo.resum import ece_remostrat
from experiments.exp5_intervals import auc_samples
from src import features_pipeline as fp
from src.state_inference import propagate
from .prepara import CACHE
from .ajust import ajusta, aplica, perdua, variables

OUT = Path('exploracio_bulbar/resultats/experts_bulbars')


def ajust_intern(v, dest, fold):
    bul = v.inici_bulbar.eq(1).to_numpy()
    val = v.fold.eq(fold).to_numpy()
    cal = bul & ~val
    interns = [np.zeros((3, len(v), 12, 4)) for _ in range(2)]
    for inner in range(5):
        if inner == fold:
            continue
        nom = ''.join(map(str, sorted([fold, inner])))
        with np.load(dest/f'{nom}.npz') as fit:
            idx = fit['idx']
            mask = v.fold.to_numpy()[idx] == inner
            for h, clau in zip(interns, ['general','especialista']):
                h[:, idx[mask]] = fit[clau][:, mask]
    for h in interns:
        np.testing.assert_allclose(h[:, cal].sum(axis=-1), 1)
    return ajusta(v[cal], *(h[:, cal] for h in interns))


def prediccions(v, dest):
    params, scores = [], {}
    for fold in range(5):
        val = v.fold.eq(fold).to_numpy()
        bul = v.inici_bulbar.eq(1).to_numpy()
        p = ajust_intern(v, dest, fold)
        w = expit(variables(v[val & bul]) @ p['adaptatiu'])
        params.append(dict(fold=fold, pes_fix=p['fix'], pes_adaptatiu=w.mean(), desviacio=w.std()))
        with np.load(dest/f'{fold}.npz') as ext:
            np.testing.assert_array_equal(ext['idx'], np.flatnonzero(val))
            base = ext['general']
            variants = aplica(v[val & bul], base[:, bul[val]], ext['especialista'], p)
        for nom, model in variants.items():
            h = base.copy()
            h[:, bul[val]] = model
            np.testing.assert_allclose(h.sum(axis=-1), 1)
            assert h.min() >= 0
            first, both, _, ever = propagate(h, ever=True)
            assert first.sum(axis=2).max() <= 1+1e-8
            np.testing.assert_allclose(ever.sum(axis=2), first[:,:,1:3].sum(axis=2)+both, atol=1e-8)
            for x in (first, both, ever):
                assert np.diff(x, axis=1).min() >= -1e-8
            loss, count = perdua(v[val], h)
            if nom not in scores:
                scores[nom] = np.full((len(v),9), np.nan)
            scores[nom][val] = np.column_stack([loss, count, first[:,[2,5,11],1:3].reshape(-1,6),both[:,-1]])
    for a in scores.values():
        assert np.isfinite(a).all()
        np.testing.assert_array_equal(a[~bul], scores['base'][~bul])
    return scores, pd.DataFrame(params)


def intervals(valors, j):
    delta = valors[:,j]-valors[:,0]
    return np.percentile(delta, [2.5,97.5])


def resum(v, scores, target):
    rows, totals = [], []
    rng = np.random.default_rng(42)
    for grup, d in [('bulbar',v[v.inici_bulbar==1]), ('no_bulbar',v[v.inici_bulbar==0]), ('global',v)]:
        a = np.stack([s[d.index] for s in scores.values()], axis=2)
        loss = a[:,0].sum(axis=0)/a[:,1].sum(axis=0)
        if grup == 'bulbar':
            ids, pac = pd.factorize(d.subject_id)
            n = len(pac)
            w = rng.multinomial(n, np.full(n,1/n), size=1000)[:,ids]
            errors = (w @ a[:,0])/(w @ a[:,1])
            y = ((d.causa==1) & (d['T']<=6)).to_numpy()
            valid = y | (d['T']>6).to_numpy()
            aucs = np.array([auc_samples(y[valid],p[valid],w[:,valid]) for p in a[:,4].T]).T
            eces = np.array([ece_remostrat(d,p,w) for p in a[:,4].T]).T
        for j, nom in enumerate(scores):
            row = dict(grup=grup,model=nom,pacients=d.subject_id.nunique(),visites=len(d),
                       perdua=loss[j],delta=loss[j]-loss[0])
            if grup == 'bulbar':
                for clau, valors in [('perdua',errors),('auc_nut6',aucs),('ece_nut6',eces)]:
                    row[clau+'_inf'],row[clau+'_sup'] = intervals(valors,j)
                row['particions_millors'] = sum(a[d.fold==f,0,j].sum()<a[d.fold==f,0,0].sum() for f in range(5))
            totals.append(row)
            for i, t in enumerate([3,6,12]):
                for k in (1,2):
                    p = a[:,1+2*i+k,j]
                    auc, casos = fp.auc_t(p,d,k,t)
                    ece, pred, obs = fp.calib_ece_aj(p,d,k,t)
                    rows.append(dict(grup=grup, model=nom, mes=t, causa=k, casos=casos,
                                     auc=auc, ece=ece, predit=pred, observat=obs))
    out = OUT/target
    out.mkdir(parents=True,exist_ok=True)
    for nom, taula in [('metriques',rows), ('comparacio',totals)]:
        pd.DataFrame(taula).to_csv(out/f'{nom}.tsv',sep='\t',index=False,float_format='%.7f')


if __name__ == '__main__':
    for target in sys.argv[1:] or ['joint_nec','joint_proc']:
        dest = CACHE/target
        v = pd.read_pickle(dest/'visites.pkl')
        scores, params = prediccions(v,dest)
        resum(v,scores,target)
        params.to_csv(OUT/target/'pesos.tsv',sep='\t',index=False,float_format='%.6f')
