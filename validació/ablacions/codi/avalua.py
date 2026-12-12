"""AUC, calibratge i comparacions aparellades de les ablacions."""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.exp5_intervals import auc_samples
from src import features_pipeline as fp
from .entrena import ARREL, CACHE, EXCLOSES, FORM, OBJECTIUS

VARIANTS = list(EXCLOSES)
HORITZONS = (3, 6, 12)


def intervals(d, pred, causa):
    """Diferència d'AUC als sis mesos. Mateixos pacients i pesos a totes les variants."""
    cas = ((d.causa == causa) & (d['T'] <= 6)).to_numpy()
    valid = cas | (d['T'] > 6).to_numpy()
    ids, pacients = pd.factorize(d.subject_id)
    n = len(pacients)
    rng = np.random.default_rng(42)
    lots = []
    for _ in range(20):
        w = rng.multinomial(n, np.full(n, 1/n), size=50)[:, ids[valid]]
        lots.append(np.column_stack([auc_samples(cas[valid], p[valid], w) for p in pred]))
    valors = np.vstack(lots)
    assert np.isfinite(valors).all()
    return np.percentile(valors - valors[:, :1], [2.5, 97.5], axis=0).T


def avalua(target):
    dades = pd.read_pickle(CACHE/f'{target}.pkl')
    pred = np.stack([np.load(CACHE/f'{target}_{k}.npy') for k in VARIANTS])
    assert pred.shape == (len(VARIANTS), 2, len(dades), 3, 3)
    files, ordre = [], []
    for i, vista in enumerate(('api','demo')):
        d = dades
        if vista == 'demo' and target == 'joint_nec':
            d = d[d.fvc_pct.notna()]
        p = pred[:, i][:, d.index]
        obs = (d.causa.isin([1, 2]) & (d['T'] <= 12)).to_numpy()
        for j, variant in enumerate(VARIANTS):
            nut, resp = p[j,obs,2,:2].T
            auc = roc_auc_score(d.loc[obs,'causa']==2, resp/(nut+resp))
            ordre.append(dict(vista=vista,variant=variant,visites=int(obs.sum()),auc_ordre_12=auc))
        for h, mesos in enumerate(HORITZONS):
            for k, fita in enumerate(('nutricio','respiracio'), 1):
                riscos = p[:,:,h,k-1]
                ic = intervals(d,riscos,k) if mesos == 6 else None
                for j, variant in enumerate(VARIANTS):
                    risc = riscos[j]
                    auc, casos = fp.auc_t(risc,d,k,mesos)
                    ece, predit, observat = fp.calib_ece_aj(risc,d,k,mesos)
                    if j == 0:
                        auc_base, ece_base = auc, ece
                    files.append(dict(vista=vista, variant=variant, variables=len(FORM)-len(EXCLOSES[variant]),
                                      mes=mesos, fita=fita, pacients=d.subject_id.nunique(), visites=len(d),
                                      casos=casos, auc=auc, delta_auc=auc-auc_base,
                                      ic_inf=ic[j,0] if ic is not None else None,
                                      ic_sup=ic[j,1] if ic is not None else None,
                                      ece=ece, delta_ece=ece-ece_base, predit=predit, observat=observat))
    for nom, taula in [('metriques',files),('ordre',ordre)]:
        pd.DataFrame(taula).to_csv(ARREL/f'resultats/{nom}_{target}.tsv',sep='\t',index=False,float_format='%.6f')


if __name__ == '__main__':
    for target in sys.argv[1:] or OBJECTIUS:
        if target not in OBJECTIUS:
            raise ValueError('Objectiu desconegut')
        avalua(target)
