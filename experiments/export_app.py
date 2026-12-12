"""Reajusta els candidats clínic i de cinc estats ja fixats només amb pacients d’entrenament."""
import argparse
import os
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd
from src import features_pipeline as fp
from experiments.exp6_data import transition_data, joint_landmarks
from experiments.exp6_states import fit_states
from experiments.exp5_bulbar import BASE, make_xgb_joint
from experiments.audit_voice import DEST


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sense-analitiques', action='store_true')
    parser.add_argument('--separats', action='store_true',
                        help='Models d\'un sol esdeveniment (45 variables) per als pacients que ja han tingut l\'altre')
    args = parser.parse_args()
    if args.separats:
        return export_separats()
    features, version, filename = BASE, 1, 'clinical.joblib'
    if args.sense_analitiques:
        from experiments.anticipacio_app import FORM
        features, version, filename = FORM, 2, 'clinical_form.joblib'
    DEST.mkdir(parents=True,exist_ok=True)
    bundle = fp.load_split_bundle('data_proc/train')
    ids = bundle['pac'].fold
    assert ids.index.is_unique and len(ids)==7800 and set(ids)==set(range(5))
    models = {}
    for target in ['joint_nec','joint_proc']:
        d = joint_landmarks(bundle,target).sort_values(['subject_id','L']).reset_index(drop=True)
        transition_data(bundle,d,target)
        assert set(d.fold)==set(range(5)) and d.subject_id.map(ids).eq(d.fold).all()
        x,y = fp.expandeix(d,features)
        models[target] = {'clinical':make_xgb_joint(4).fit(x,y),'states':fit_states(d,features)}
        print(target,d.subject_id.nunique(),len(d),flush=True)
    with NamedTemporaryFile(dir=DEST, delete=False) as tmp:
        path = tmp.name
    try:
        joblib.dump(dict(version=version,features=features,models=models), path,compress=3)
        os.replace(path, DEST/filename)
    finally:
        if os.path.exists(path):
            os.unlink(path)


def export_separats():
    """single_form.joblib: un XGBoost per esdeveniment (contra la mort), 45 variables, tots els landmarks
    d'entrenament. Validació: experiments/exp12_separats.py."""
    from experiments.anticipacio_app import FORM
    from src.train_final import make_xgb
    DEST.mkdir(parents=True, exist_ok=True)
    bundle = fp.load_split_bundle('data_proc/train')
    models = {}
    for ev in ('gastro_proc', 'vni_proc', 'deglucio2', 'vc50'):
        lm = fp.build_landmarks(bundle, ev, censor_mode='mid')
        assert set(lm.fold) == set(range(5))
        x, y = fp.expandeix(lm, FORM)
        models[ev] = make_xgb(ev, n_jobs=8).fit(x, y)
        print(ev, lm.subject_id.nunique(), len(lm), flush=True)
    with NamedTemporaryFile(dir=DEST, delete=False) as tmp:
        path = tmp.name
    try:
        joblib.dump(dict(version=1, features=FORM, models=models), path, compress=3)
        os.replace(path, DEST/'single_form.joblib')
    finally:
        if os.path.exists(path):
            os.unlink(path)


if __name__ == '__main__':
    main()
