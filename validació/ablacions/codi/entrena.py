"""Reentrenament del model de cinc estats per blocs de variables, només a train."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

from experiments.anticipacio_app import FORM, training_frame, validation_views
from experiments.exp6_states import fit_states
from src import features_pipeline as fp
from src.state_inference import predict_states

ARREL = Path('validació/ablacions')
CACHE = Path('data_proc/pilot/ablacions_45')
OBJECTIUS = ('joint_nec', 'joint_proc')
Q3 = {'Q3_Swallowing', 'pend_Q3', 'bulbar3', 'pend_bulbar', 'pend_bulbar_90d',
      'accel_bulbar', 'dfs_inici', 'bulbar_ratio'}
BULBAR = Q3 | {'Q1_Speech', 'Q2_Salivation', 'inici_bulbar'}
CV = set(fp.FEATS_SVC) | {'fvc_L','fvc_pct','fvc_rel','pend_fvc_L','dies_fvc','pend_vc_90d'}
RESP = CV | {'disp','R_2_Orthopnea','pend_disp','resp_rate','pend_resp_rate'}
EVOLUCIO = {k for k in FORM if k.startswith(('pend_', 'accel_', 'dies_'))}
EVOLUCIO.update({'fvc_rel','vc_rel','pes_canvi_pct','dfs_inici'})
EXCLOSES = {'base':set(), 'A':Q3, 'B':BULBAR, 'C':CV, 'D':RESP, 'E':BULBAR|RESP, 'F':EVOLUCIO}


def entrena(d, target, variant):
    cols = [k for k in FORM if k not in EXCLOSES[variant]]
    pred = np.full((2,len(d),3,3), np.nan)
    for fold in range(5):
        tr, va = d[d.fold != fold], d[d.fold == fold]
        assert len(va) and set(va.subject_id).isdisjoint(tr.subject_id)
        model = fit_states(tr, cols)
        assert list(model.feature_names_in_) == cols + ['mes','state']
        for i, nom in enumerate(('api','demo')):
            vista = validation_views(va)[nom]
            primer, tots, _ = predict_states(model, vista, cols)
            assert np.all(primer.sum(axis=2) <= 1+1e-8)
            assert np.all(tots <= primer[:,:,1:3].sum(axis=2)+1e-8)
            pred[i,va.index] = primer[:,[2,5,11],1:]
    assert np.isfinite(pred).all() and (np.diff(pred,axis=2)>=-1e-8).all()
    np.save(CACHE/f'{target}_{variant}.npy', pred)
    print(target, variant, len(cols), flush=True)


def main():
    assert len(FORM) == len(set(FORM)) == 45
    assert all(v <= set(FORM) for v in EXCLOSES.values())
    CACHE.mkdir(parents=True,exist_ok=True)
    b = fp.load_split_bundle('data_proc/pilot/data_proc/train')
    assert len(b['pac']) == 7800 and b['pac'].index.is_unique
    for target in OBJECTIUS:
        d = training_frame(b, target)
        assert d.groupby('subject_id').fold.nunique().max() == 1
        d[['subject_id','fold','T','causa','fvc_pct']].to_pickle(CACHE/f'{target}.pkl')
        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(lambda variant: entrena(d,target,variant), EXCLOSES))
    resum = pd.DataFrame({k:[int(c in v) for c in FORM] for k,v in EXCLOSES.items()},index=FORM)
    resum.to_csv(ARREL/'resultats/exclusions.tsv',sep='\t',index_label='variable')


if __name__ == '__main__':
    main()
