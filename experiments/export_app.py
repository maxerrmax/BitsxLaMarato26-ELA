"""Reajusta els candidats clínic i de cinc estats ja fixats només amb pacients d’entrenament."""
import joblib
import pandas as pd
from src import features_pipeline as fp
from experiments.exp6_data import transition_data, joint_landmarks
from experiments.exp6_states import fit_states
from experiments.exp5_bulbar import BASE, make_xgb_joint
from experiments.audit_voice import DEST


def main():
    DEST.mkdir(parents=True,exist_ok=True)
    bundle = fp.load_split_bundle('data_proc/train')
    ids = bundle['pac'].fold
    assert ids.index.is_unique and len(ids)==7800 and set(ids)==set(range(5))
    models = {}
    for target in ['joint_nec','joint_proc']:
        d = joint_landmarks(bundle,target).sort_values(['subject_id','L']).reset_index(drop=True)
        transition_data(bundle,d,target)
        assert set(d.fold)==set(range(5)) and d.subject_id.map(ids).eq(d.fold).all()
        x,y = fp.expandeix(d,BASE)
        models[target] = {'clinical':make_xgb_joint(4).fit(x,y),'states':fit_states(d)}
        print(target,d.subject_id.nunique(),len(d),flush=True)
    joblib.dump(dict(version=1,features=BASE,models=models), DEST/'clinical.joblib',compress=3)


if __name__ == '__main__':
    main()
