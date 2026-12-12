"""Calibratge de la versió 2 i auditoria per inici bulbar en cinc particions d'entrenament."""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from experiments.anticipacio_app import FORM, training_frame, validation_views
from experiments.exp6_states import fit_states
from src import features_pipeline as fp
from src.state_inference import predict_states


def prediccions(d):
    riscos = {nom: np.full((len(d), 12, 4), np.nan) for nom in ('api', 'demo')}
    for fold in range(5):
        val = d[d.fold == fold]
        tr = d[d.fold != fold]
        assert len(val) and set(val.subject_id).isdisjoint(tr.subject_id)
        model = fit_states(tr, FORM)
        for nom, vista in validation_views(val).items():
            riscos[nom][val.index] = predict_states(model, vista, FORM)[0]
        print('Partició completada', fold, flush=True)
    return riscos


def main():
    parser = ArgumentParser()
    parser.add_argument('--train', type=Path, default=Path('data_proc/train'))
    args = parser.parse_args()
    if args.train.resolve().name != 'train':
        parser.error('Cal indicar la carpeta train')
    bundle = fp.load_split_bundle(args.train)
    assert len(bundle['pac']) == 7800 and bundle['pac'].index.is_unique
    files, decils = [], []
    for target in ('joint_nec', 'joint_proc'):
        d = training_frame(bundle, target)
        for nom, riscos in prediccions(d).items():
            assert np.isfinite(riscos).all()
            valid = d.fvc_pct.notna() if nom == 'demo' and target == 'joint_nec' else d.index >= 0
            v = d.loc[valid]
            for k in (1, 2):
                grups = {'global': v, 'bulbar': v[v.inici_bulbar == 1],
                         'no_bulbar': v[v.inici_bulbar == 0]}
                for grup, mostra in grups.items():
                    p = riscos[mostra.index, 5, k]
                    ece, predit, observat = fp.calib_ece_aj(p, mostra, k)
                    auc, casos = fp.auc_t(p, mostra, k)
                    files.append(dict(objectiu=target, vista=nom, causa=k, grup=grup,
                                      pacients=mostra.subject_id.nunique(), visites=len(mostra),
                                      casos=casos, auc=auc, ece=ece, predit=predit, observat=observat))
                p12 = riscos[v.index, 11, k]
                bins = pd.qcut(p12, 10, labels=False, duplicates='drop')
                for i in np.unique(bins):
                    g = v.iloc[bins == i]
                    obs = fp.aalen_johansen_cif(g['T'], g.causa, event_of_interest=k, horizon=12)
                    decils.append(dict(escenari=nom, model='sense_analitiques', target=target,
                                       cause=k, month=12, decile=int(i+1), visits=len(g),
                                       predicted=p12[bins == i].mean(), observed=obs))
    out = Path('exploracio_bulbar/resultats/calibratge_demo')
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(files).to_csv(out/'resum.tsv', sep='\t', index=False, float_format='%.5f')
    pd.DataFrame(decils).to_csv(out/'calibratge_estats.csv', index=False)


if __name__ == '__main__':
    main()
