"""Comprovació longitudinal de les quatre alternatives amb el cas fictici de la demo."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

from experiments.anticipacio_app import FORM, training_frame
from experiments.exp6_states import fit_states
from src import features_pipeline as fp
from src import interpretabilitat as interp
from src.inference import visit_features
from src.state_inference import propagate
from .ajust import aplica
from .avalua import ajust_intern, OUT
from .prepara import CACHE, transicions


def comprova():
    cas = json.loads(Path('examples/visit.json').read_text())
    assert cas['bulbar_onset']
    anterior = dict(cas, visits=cas['visits'][:-1])
    target = 'joint_nec'
    dest = CACHE/target
    v = pd.read_pickle(dest/'visites.pkl')
    params = ajust_intern(v, dest, 0)
    d = training_frame(fp.load_split_bundle('data_proc/pilot/data_proc/train'), target)
    tr = d[d.fold != 0]
    general = fit_states(tr, FORM)
    expert = fit_states(tr[tr.inici_bulbar == 1], FORM)

    def avalua(x):
        variants = aplica(x, transicions(general, x), transicions(expert, x), params)
        return np.stack([propagate(h)[0][:,:,1:] for h in variants.values()], axis=1)

    joc = interp._Joc(interp._intern(cas), interp._intern(anterior), 'longitudinal')
    grups = [[joc.jugadors.index(k) for k in grup if k in joc.jugadors]
             for _, grup in interp.GRUPS.values()]
    def valor(mascares):
        memo = {}
        x = [interp._caracteristiques(*joc.hibrid(m), memo, FORM) for m in mascares]
        return avalua(pd.DataFrame(x, columns=FORM))

    phi, inici, final = interp.owen([g for g in grups if g], valor)
    real = avalua(pd.concat([visit_features(anterior),visit_features(cas)], ignore_index=True))
    np.testing.assert_allclose([inici, final], real, atol=1e-9)
    np.testing.assert_allclose(phi.sum(axis=0)+inici, final, atol=1e-9)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT/'owen.txt').write_text('Cas sintètic de dues visites, joint_nec, partició 0. '
        'Paritat i additivitat verificades als dotze mesos per separat per a les cinc variants. '
        f'Error absolut màxim de la suma: {np.max(abs(phi.sum(axis=0)+inici-final)):.3g}.\n')


if __name__ == '__main__':
    comprova()
