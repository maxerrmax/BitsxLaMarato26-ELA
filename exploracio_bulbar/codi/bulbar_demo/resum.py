"""Mètriques agregades amb remostreig aparellat per pacient."""
import numpy as np
import pandas as pd

from experiments.exp5_intervals import auc_samples
from src import features_pipeline as fp


def ece_remostrat(d, p, pesos):
    # Decils fixats amb les prediccions fora de mostra. Censura i empats com a fp.
    bins = pd.qcut(p, 10, labels=False, duplicates='drop')
    error = np.zeros(len(pesos))
    for b in np.unique(bins):
        idx = np.flatnonzero(bins == b)
        temps = d['T'].to_numpy()[idx]
        causa = d.causa.to_numpy()[idx]
        ordre = np.argsort(temps)
        idx = idx[ordre]
        temps, causa = temps[ordre], causa[ordre]
        w = pesos[:, idx]
        inici = np.r_[0, np.flatnonzero(np.diff(temps))+1]
        exposats = w[:, ::-1].cumsum(axis=1)[:, ::-1][:, inici]
        limit = temps[inici] <= 6
        def taxa(mask):
            events = np.add.reduceat(w * mask, inici, axis=1)
            return (events / np.maximum(exposats, 1))[:, limit]
        supervivencia = np.cumprod(1-taxa(causa != 0), axis=1)
        abans = np.column_stack([np.ones(len(w)), supervivencia])[:, :-1]
        obs = (abans * taxa(causa == 1)).sum(axis=1)
        error += np.abs(w @ p[idx] - w.sum(axis=1)*obs)
    return error / pesos.sum(axis=1)


def escriu(v, pred, out):
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    files = []
    for nom, d in [('bulbar', v[v.inici_bulbar == 1]), ('no_bulbar', v[v.inici_bulbar == 0]), ('global', v)]:
        ids, pac = pd.factorize(d.subject_id)
        n = len(pac)
        scores = pred.loc[d.index]
        y = ((d.causa == 1) & (d['T'] <= 6)).to_numpy()
        valid = y | (d['T'] > 6).to_numpy()
        mostres = []
        for lot in range(10):
            w = rng.multinomial(n, np.full(n, 1/n), size=100)[:, ids]
            if lot == 0:
                w = np.vstack([np.ones(len(d)), w])
            mesures = []
            for p in scores.to_numpy().T:
                auc = auc_samples(y[valid], p[valid], w[:, valid])
                mesures.append(np.column_stack([auc, ece_remostrat(d, p, w)]))
            mostres.append(np.stack(mesures, axis=1))
        m = np.concatenate(mostres)
        for j, model in enumerate(scores):
            p = scores[model].to_numpy()
            ece, predit, observat = fp.calib_ece_aj(p, d)
            auc, casos = fp.auc_t(p, d)
            np.testing.assert_allclose(m[0,j], [auc, ece], atol=1e-8)
            row = dict(grup=nom, model=model, pacients=n, visites=len(d), casos=casos,
                       predit=predit, observat=observat)
            for i, metrica in enumerate(['auc','ece']):
                val = m[:,j,i]
                delta = val - m[:,0,i]
                row[metrica] = val[0]
                row[metrica+'_delta'] = delta[0]
                row[metrica+'_inf'], row[metrica+'_sup'] = np.percentile(delta[1:], [2.5,97.5])
            files.append(row)
    taula = pd.DataFrame(files)
    taula.to_csv(out/'metriques.tsv', sep='\t', index=False, float_format='%.6f')
    (out/'resum.txt').write_text(taula.to_string(index=False, float_format='%.5f')+'\n')
