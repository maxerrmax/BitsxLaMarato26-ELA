"""Diagnòstics de validació sense accedir al conjunt de prova. Les corbes de decisió són exploratòries."""
import numpy as np
import pandas as pd
from pathlib import Path
from experiments.exp6_data import CACHE
from experiments.exp5_bulbar import BASE, make_xgb_joint
from src import features_pipeline as fp

OUT = Path('results/audit')
BULBAR = ['Q1_Speech','Q2_Salivation','Q3_Swallowing','bulbar3','pend_bulbar',
          'pend_Q3','pend_bulbar_90d','accel_bulbar','bulbar_ratio','dfs_inici']


def incidence(g, k, h):
    return fp.aalen_johansen_cif(g['T'],g.causa,event_of_interest=k,horizon=h)


def diagnostics(d, p, target):
    calibration, curves = [], []
    for k in (1,2,3):
        for h in (3,6,12):
            risk = p[:,h-1,k]
            bins = pd.qcut(risk,10,labels=False,duplicates='drop')
            for decile in np.unique(bins):
                selected = bins==decile
                calibration.append(dict(target=target,cause=k,month=h,decile=decile+1,
                    visits=selected.sum(),predicted=risk[selected].mean(),observed=incidence(d[selected],k,h)))
            if k==3:
                continue
            all_risk = incidence(d,k,h)
            for threshold in np.arange(5,51,5)/100:
                selected = risk>=threshold
                observed = incidence(d[selected],k,h) if selected.any() else 0
                curves.append(dict(target=target,cause=k,month=h,threshold=threshold,
                    selected=selected.sum(),nb_model=selected.mean()*(observed-threshold)/(1-threshold),
                    nb_all=(all_risk-threshold)/(1-threshold),nb_none=0))
    return calibration, curves


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    calibration, curves, sensitivity = [], [], []
    for target in ['joint_proc','joint_nec']:
        d = pd.read_pickle(CACHE/(target+'.pkl'))
        p = np.zeros((len(d),12,4))
        for fold in range(5):
            val = d.fold==fold
            p[val] = np.load(CACHE/f'{target}_{fold}_clinical.npy')
            if target!='joint_proc':
                continue
            tr, va = d[~val],d[val]
            assert not set(tr.subject_id) & set(va.subject_id)
            cols = [c for c in BASE if c not in BULBAR]
            x,y = fp.expandeix(tr,cols)
            reduced = make_xgb_joint(4).fit(x,y)
            pred = fp.cif(reduced,va,cols,n_classes=4)
            for model, risk in [('clinical',p[val,5,1]),('retrained_without_bulbar',pred[:,5,1])]:
                sensitivity.append(dict(model=model,fold=fold,auc=fp.auc_t(risk,va)[0],
                                        ece=fp.calib_ece_aj(risk,va)[0]))
        c, n = diagnostics(d,p,target)
        calibration.extend(c)
        curves.extend(n)
    for name, rows in [('calibration',calibration),('decision',curves),('bulbar',sensitivity)]:
        pd.DataFrame(rows).to_csv(OUT/(name+'.tsv'),sep='\t',index=False)
    print(pd.DataFrame(sensitivity).groupby('model')[['auc','ece']].mean())


if __name__ == '__main__':
    main()
