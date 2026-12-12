"""Memòria cau privada d’entrenament per a la comparació longitudinal."""
from pathlib import Path
import numpy as np
import pandas as pd
from src import features_pipeline as fp
from experiments.exp4_joint import joint_landmarks

CACHE = Path('data_proc/pilot/exp6')
OUT = Path('results/experiments/exp6')


def transition_data(b, d, target):
    pac = b['pac']
    a, r = fp.JOINT_TARGETS[target]
    # La segona fita s’infereix de l’interval amb el mateix ajust per PEG.
    times = []
    for name in (a, r):
        t = ((pac[name+'_tlo'] + pac[name+'_thi']) / 2).where(pac[name+'_estat']=='esdeveniment')
        if name == 'gastro_proc':
            ae = pd.Series(b['t_ae_gastro']).reindex(pac.index)
            exact = (ae > pac.t0) & ((ae < pac[name+'_thi']) |
                    ((pac[name+'_estat']=='cap') & (ae <= pac.t_ult_alsfrs)))
            t = t.mask(exact, ae)
        times.append(t)
    first_n = d.causa == 1
    sid = d.subject_id
    second = sid.map(times[1]).where(first_n, sid.map(times[0]))
    last = sid.map(pac[r+'_tult']).where(first_n, sid.map(pac[a+'_tult']))
    death = sid.map(pac.Td)
    death = death.where(death <= last + fp.SEP_LANDMARK)
    second = second.where(second <= last)
    end = pd.concat([second, death], axis=1).min(axis=1).fillna(last)
    after = (end - d.L)/fp.MES
    observed = d.causa.isin([1, 2]) & (after > d['T'])
    d['after'] = after.where(observed)
    d['next'] = np.select([observed & end.eq(death), observed & end.eq(second)],
                          [3, 3-d.causa], default=0)


def auxiliary(b, d):
    # Mesura registrada més propera als mesos 3 i 6 amb un marge de 30 dies.
    aux = np.full((len(d), 2, 3), np.nan, dtype='f')
    q = {s: (g.t.to_numpy(), g.Q3_Swallowing.to_numpy()) for s,g in b['fr_map'].items()}
    for i, (sid, day) in enumerate(zip(d.subject_id, d.L)):
        vc = b['vcg_map'].get(sid)
        wt = b['vsg_map'].get(sid)
        series = [q[sid], (vc['t'], vc['pct']) if vc else None, (wt['t'], wt['kg']) if wt else None]
        for j, pair in enumerate(series):
            if pair is None:
                continue
            t, v = pair
            for k, h in enumerate([3, 6]):
                dist = abs(t - day - h*fp.MES)
                ok = np.flatnonzero((dist <= 30) & np.isfinite(v))
                if ok.size:
                    aux[i,k,j] = v[ok[dist[ok].argmin()]]
    return aux


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    bundle = fp.load_split_bundle('data_proc/pilot/data_proc/train')
    assert set(bundle['pac'].fold)==set(range(5))
    for target in ('joint_nec','joint_proc'):
        frame = joint_landmarks(bundle, target).sort_values(['subject_id','L']).reset_index(drop=True)
        transition_data(bundle, frame, target)
        aux = auxiliary(bundle, frame)
        print(target, frame['next'].value_counts().to_dict(), np.isfinite(aux).sum(axis=0), flush=True)
        frame.to_pickle(CACHE/(target+'.pkl'))
        np.save(CACHE/(target+'.npy'), aux)
