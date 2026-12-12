"""Discriminació per tipus d’inici i deglució actual en visites fora de mostra."""
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.exp5_intervals import auc_samples
from src.features_pipeline import auc_t
from src.state_inference import propagate
from .experts_bulbars.prepara import CACHE

OUT = Path('exploracio_bulbar/resultats')


def visites():
    dest = CACHE / 'joint_nec'
    d = pd.read_pickle(dest / 'visites.pkl')
    assert d.groupby('subject_id').fold.nunique().max() == 1
    for fold in range(5):
        with np.load(dest / f'{fold}.npz') as fit:
            idx = fit['idx']
            np.testing.assert_array_equal(idx, d.index[d.fold == fold])
            d.loc[idx, 'risc'] = propagate(fit['general'])[0][:, 5, 1]
    assert d.risc.between(0, 1).all()
    return d


def remostreig(d, rng):
    ids, pacients = pd.factorize(d.subject_id)
    n = len(pacients)
    casos = ((d.causa == 1) & (d['T'] <= 6)).to_numpy()
    valid = casos | (d['T'] > 6).to_numpy()
    resultats = []
    for _ in range(20):
        pesos = rng.multinomial(n, np.full(n, 1/n), size=100)
        resultats.append(auc_samples(casos[valid], d.risc.to_numpy()[valid], pesos[:, ids[valid]]))
    return np.concatenate(resultats)


def main():
    d = visites()
    rng = np.random.default_rng(42)
    files, contrasts = [], []
    for q3 in ('tots', 3, 4):
        mostres, auc = {}, {}
        for inici in (0, 1):
            grup = d[d.inici_bulbar == inici]
            v = grup if q3 == 'tots' else grup[grup.Q3_Swallowing == q3]
            auc[inici], casos = auc_t(v.risc, v)
            mostres[inici] = remostreig(v, rng)
            inf, sup = np.nanpercentile(mostres[inici], [2.5, 97.5])
            files.append(dict(q3=q3, inici='bulbar' if inici else 'no_bulbar',
                              pacients=v.subject_id.nunique(), visites=len(v), fraccio=len(v)/len(grup),
                              casos=casos, auc=auc[inici], inf=inf, sup=sup))
        inf, sup = np.nanpercentile(mostres[1]-mostres[0], [2.5, 97.5])
        contrasts.append(dict(q3=q3, diferencia=auc[1]-auc[0], inf=inf, sup=sup))
    OUT.mkdir(parents=True, exist_ok=True)
    for nom, taula in [('q3', files), ('contrast_q3', contrasts)]:
        pd.DataFrame(taula).to_csv(OUT/f'{nom}.tsv', sep='\t', index=False, float_format='%.6f')


if __name__ == '__main__':
    main()
