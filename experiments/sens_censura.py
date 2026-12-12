"""Sensibilitat de la censura del model conjunt (només entrenament, 5 folds per pacient).

Creua dues polítiques per als intervals solapats amb tres marges per a la mort, sempre amb el mateix model
(multiestat, 53 variables de experiments.exp5_bulbar.BASE):
  - solapament 'censura': l'actual de exp4_joint.joint_landmarks (censura a min(lo1, lo2));
  - solapament 'punt_mig': no es censura; l'ordre és el dels punts mitjos. En cas d'empat guanya la nutrició,
    perquè build_landmarks ordena per (temps, causa);
  - marge de mort 0, 60 o 180 dies després del seguiment comú.
Mètriques sobre les prediccions fora de fold, amb IC95% per bootstrap de pacients.
Executar des de l'arrel: python -m experiments.sens_censura --root data_proc/pilot/data_proc
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from experiments.exp5_bulbar import BASE, make_xgb_joint
from experiments.exp6_states import fit_states
from src import features_pipeline as fp
from src.state_inference import predict_states


def joint_landmarks(bundle, target, overlap, margin):
    """Còpia de exp4_joint.joint_landmarks amb la política de solapament i el marge de mort com a paràmetres."""
    df = fp.build_landmarks(bundle, target)
    pac = bundle['pac']
    a, b = fp.JOINT_TARGETS[target]
    lo1, hi1 = pac[a + '_tlo'], pac[a + '_thi']
    if target == 'joint_proc':
        ae = pd.Series(bundle['t_ae_gastro']).reindex(pac.index)
        exact = (ae > pac.t0) & ((ae < hi1) | ((pac[a + '_estat'] == 'cap') & (ae <= pac.t_ult_alsfrs)))
        lo1, hi1 = lo1.mask(exact, ae), hi1.mask(exact, ae)
    lo2, hi2 = pac[b + '_tlo'], pac[b + '_thi']
    end = pac[[a + '_tult', b + '_tult']].min(axis=1, skipna=False)
    death = pac.Td.between(end, end + margin)
    end = end.mask(death, pac.Td)
    ov = (lo1 < hi2) & (lo2 < hi1)
    if overlap == 'censura':
        end = end.mask(ov, pd.concat([lo1, lo2], axis=1).min(axis=1))
    elif overlap == 'punt_mig':
        # l'ordre ve dels punts mitjos de build_landmarks; el seguiment s'estén fins al primer d'ells
        first = pd.concat([(lo1 + hi1) / 2, (lo2 + hi2) / 2], axis=1).min(axis=1)
        end = end.mask(ov, pd.concat([end, first], axis=1).max(axis=1))
    remaining = (df.subject_id.map(end) - df.L) / fp.MES
    cens = (df['T'] > remaining) | (df.causa == 0)
    df.loc[cens, 'causa'] = 0
    df.loc[cens, 'T'] = remaining[cens]
    df = df.loc[remaining > 0].copy()
    df.attrs['overlap_patients'] = int(ov[ov].index.isin(df.subject_id).sum())
    return df.sort_values(['subject_id', 'L']).reset_index(drop=True)


def transition_data(b, d, target, margin):
    """Còpia de exp6_data.transition_data amb el marge de mort com a paràmetre."""
    pac = b['pac']
    a, r = fp.JOINT_TARGETS[target]
    times = []
    for name in (a, r):
        t = ((pac[name + '_tlo'] + pac[name + '_thi']) / 2).where(pac[name + '_estat'] == 'esdeveniment')
        if name == 'gastro_proc':
            ae = pd.Series(b['t_ae_gastro']).reindex(pac.index)
            exact = (ae > pac.t0) & ((ae < pac[name + '_thi']) |
                    ((pac[name + '_estat'] == 'cap') & (ae <= pac.t_ult_alsfrs)))
            t = t.mask(exact, ae)
        times.append(t)
    first_n = d.causa == 1
    sid = d.subject_id
    second = sid.map(times[1]).where(first_n, sid.map(times[0]))
    last = sid.map(pac[r + '_tult']).where(first_n, sid.map(pac[a + '_tult']))
    death = sid.map(pac.Td)
    death = death.where(death <= last + margin)
    second = second.where(second <= last)
    end = pd.concat([second, death], axis=1).min(axis=1).fillna(last)
    after = (end - d.L) / fp.MES
    observed = d.causa.isin([1, 2]) & (after > d['T'])
    d['after'] = after.where(observed)
    d['next'] = np.select([observed & end.eq(death), observed & end.eq(second)], [3, 3 - d.causa], default=0)


def metrics(d, p, both):
    out = {}
    for k, lab in ((1, 'nut'), (2, 'resp')):
        out[f'auc_{lab}_6'] = fp.auc_t(p[:, 5, k], d, k, 6)[0]
        out[f'ece_{lab}_6'] = fp.calib_ece_aj(p[:, 5, k], d, k, 6)[0]
    for k, lab in ((1, 'nut'), (2, 'resp'), (3, 'mort')):
        out[f'aj_{lab}_12'] = fp.aalen_johansen_cif(d['T'], d.causa, event_of_interest=k, horizon=12)
        out[f'pred_{lab}_12'] = float(p[:, 11, k].mean())
    m = (d.causa.isin([1, 2]) & (d['T'] <= 12)).to_numpy()
    q = p[m, 11]
    out['order_auc'] = roc_auc_score(d.causa[m] == 2, q[:, 2] / (q[:, 1] + q[:, 2]))
    ev = (d['next'].isin([1, 2]) & (d.after <= 12)).to_numpy()
    neg = ((d['T'] > 12) | (d.causa == 3) | (d.after > 12) | (d['next'] == 3)).to_numpy()
    kn = ev | neg
    out['both_auc'] = roc_auc_score(ev[kn], both[kn, 11]) if ev[kn].any() else np.nan
    out['both_cases'] = int(ev.sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path('data_proc/pilot/data_proc'))
    ap.add_argument('--targets', nargs='+', default=['joint_proc', 'joint_nec'])
    ap.add_argument('--overlaps', nargs='+', default=['censura', 'punt_mig'])
    ap.add_argument('--margins', nargs='+', type=int, default=[0, 60, 180])
    ap.add_argument('--boot', type=int, default=200)
    ap.add_argument('--out', type=Path, default=Path('results/sensibilitat_censura'))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    bundle = fp.load_split_bundle(str(a.root / 'train'))
    rows = []
    for target in a.targets:
        for overlap in a.overlaps:
            for margin in a.margins:
                t0 = perf_counter()
                d = joint_landmarks(bundle, target, overlap, margin)
                transition_data(bundle, d, target, margin)
                p = np.zeros((len(d), 12, 4)); both = np.zeros((len(d), 12))
                for fold in range(5):
                    tr, va = d.fold != fold, d.fold == fold
                    assert not set(d.subject_id[tr]) & set(d.subject_id[va])
                    first, bb, _ = predict_states(fit_states(d[tr]), d[va], BASE)
                    p[va.to_numpy(), :, 1:] = first[:, :, 1:]
                    both[va.to_numpy()] = bb
                row = dict(target=target, solapament=overlap, marge_mort_dies=margin,
                           pacients=d.subject_id.nunique(), landmarks=len(d),
                           pacients_solapats=d.attrs['overlap_patients'], **metrics(d, p, both))
                # IC95% per bootstrap de pacients
                rng = np.random.default_rng(fp.SEED)
                ids = d.subject_id.unique()
                pos = d.groupby('subject_id').indices
                boots = []
                for _ in range(a.boot):
                    s = np.concatenate([pos[i] for i in rng.choice(ids, len(ids))])
                    db = d.iloc[s].reset_index(drop=True)
                    try:
                        boots.append(metrics(db, p[s], both[s]))
                    except ValueError:
                        continue
                bt = pd.DataFrame(boots)
                for c in ('auc_nut_6', 'auc_resp_6', 'order_auc', 'both_auc', 'aj_nut_12', 'aj_resp_12', 'aj_mort_12'):
                    row[c + '_lo'], row[c + '_hi'] = bt[c].quantile([.025, .975]).to_numpy()
                row['segons'] = round(perf_counter() - t0)
                rows.append(row)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()
                       if not k.endswith(('_lo', '_hi'))}, flush=True)
                pd.DataFrame(rows).to_csv(a.out / 'taula.tsv', sep='\t', index=False)


if __name__ == '__main__':
    main()
