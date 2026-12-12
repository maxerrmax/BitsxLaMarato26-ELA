"""Comparació de quatre estratègies per a deglució primer a sis mesos."""
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from experiments.anticipacio_app import FORM, training_frame, validation_views
from experiments.exp6_states import fit_states
from src import features_pipeline as fp
from src.state_inference import predict_states

OUT = Path('exploracio_bulbar/resultats/bulbar_demo')
FOLDS = range(5)


def risc(model, visites):
    return predict_states(model, visites, FORM)[0][:, 5, 1]


def recalibra(mostra, pred, nous):
    # Desplaçament únic dels log-odds per igualar la incidència d'Aalen–Johansen.
    obs = fp.aalen_johansen_cif(mostra['T'], mostra.causa, event_of_interest=1, horizon=6)
    z = logit(np.clip(pred, 1e-7, 1-1e-7))
    delta = brentq(lambda a: expit(z+a).mean()-obs, -30, 30)
    return expit(logit(np.clip(nous, 1e-7, 1-1e-7))+delta)


def valida(d):
    assert d.groupby('subject_id').fold.nunique().max() == 1
    v = validation_views(d)['demo'].loc[d.fvc_pct.notna()].reset_index(drop=True)
    bul = v.inici_bulbar.eq(1)
    # Cada parella exclou tant la partició externa com la de calibratge intern.
    interns = np.full((5, len(v)), np.nan)
    for a, b in combinations(FOLDS, 2):
        model = fit_states(d[~d.fold.isin([a, b])], FORM)
        for extern, intern in [(a, b), (b, a)]:
            idx = bul & v.fold.eq(intern)
            interns[extern, idx] = risc(model, v[idx])
        print('Calibratge intern', a, b, flush=True)

    resultats = pd.DataFrame(index=v.index, columns=['base','A','B','C','D'], dtype=float)
    for fold in FOLDS:
        tr = d[d.fold != fold]
        val = v.fold.eq(fold)
        assert not set(tr.subject_id).intersection(v[val].subject_id)
        general = risc(fit_states(tr, FORM), v[val])
        resultats.loc[val, :] = general[:, None]
        sub = tr[tr.inici_bulbar == 1]
        especial = risc(fit_states(sub, FORM), v[val & bul])
        # Duplicar una vegada cada trajectòria bulbar equival a pes 2 per fila mensual.
        doble = pd.concat([tr, sub], ignore_index=True)
        resultats.loc[val, 'C'] = risc(fit_states(doble, FORM), v[val])
        base = resultats.loc[val & bul, 'base'].to_numpy()
        cal = bul & ~val
        resultats.loc[val & bul, 'A'] = recalibra(v[cal], interns[fold, cal], base)
        resultats.loc[val & bul, 'B'] = especial
        resultats.loc[val & bul, 'D'] = (base + especial)/2
        print('Partició externa', fold, flush=True)
    assert np.isfinite(resultats).all().all()
    return v, resultats


if __name__ == '__main__':
    bundle = fp.load_split_bundle('data_proc/pilot/data_proc/train')
    assert len(bundle['pac']) == 7800 and bundle['pac'].index.is_unique
    dades = training_frame(bundle, 'joint_nec')
    visites, pred = valida(dades)
    from .resum import escriu
    escriu(visites, pred, OUT)
