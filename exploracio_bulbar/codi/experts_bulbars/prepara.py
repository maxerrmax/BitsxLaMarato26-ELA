"""Prediccions internes i externes per comparar experts del model multiestat."""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from experiments.anticipacio_app import FORM, training_frame, validation_views
from experiments.exp6_states import fit_states
from src import features_pipeline as fp
from src.state_inference import propagate, predict_states

CACHE = Path('data_proc/pilot/experts_bulbars')


def transicions(model, v):
    x = pd.concat([v[FORM]]*12, ignore_index=True)
    x['mes'] = np.repeat(np.arange(1, 13), len(v))
    blocs = []
    for estat in range(3):
        x['state'] = estat
        p = model.predict_proba(x).astype(float)
        if estat:
            p[:, estat] = 0
        p /= p.sum(axis=1, keepdims=True)
        blocs.append(p.reshape(12, len(v), 4).transpose(1, 0, 2))
    h = np.stack(blocs)
    np.testing.assert_allclose(propagate(h[:, :5])[0], predict_states(model, v.iloc[:5], FORM)[0])
    return h


def prepara(target, d):
    assert d.groupby('subject_id').fold.nunique().max() == 1
    v = validation_views(d)['demo']
    if target == 'joint_nec':
        v = v[v.fvc_pct.notna()]
    v = v.reset_index(drop=True)
    dest = CACHE / target
    dest.mkdir(parents=True, exist_ok=True)
    v.to_pickle(dest/'visites.pkl')
    for n in (1, 2):
        for exclosos in combinations(range(5), n):
            tr = d[~d.fold.isin(exclosos)]
            val = v[v.fold.isin(exclosos)]
            if n == 2:
                val = val[val.inici_bulbar == 1]
            assert set(tr.subject_id).isdisjoint(val.subject_id)
            general = transicions(fit_states(tr, FORM), val)
            especialista = transicions(fit_states(tr[tr.inici_bulbar == 1], FORM), val[val.inici_bulbar == 1])
            np.savez(dest/''.join(map(str,exclosos)), idx=val.index.to_numpy(),
                     general=general, especialista=especialista)
            print(target, exclosos, flush=True)


if __name__ == '__main__':
    b = fp.load_split_bundle('data_proc/pilot/data_proc/train')
    assert len(b['pac']) == 7800 and b['pac'].index.is_unique
    for target in ('joint_nec', 'joint_proc'):
        prepara(target, training_frame(b, target))
