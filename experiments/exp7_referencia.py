"""Perfil de referència agregat per a les explicacions transversals (src/interpretabilitat.py).

Executar des de l'arrel amb python -m experiments.exp7_referencia. Llegeix només particions
d'entrenament i escriu medianes de milers de landmarks; no desa cap fila individual.
"""
import json
import sys
from pathlib import Path

import numpy as np

from experiments.exp4_joint import joint_landmarks
from src import features_pipeline as fp

ROOT = Path('data_proc/pilot/data_proc/train')
OUT = Path('src/interpretabilitat_referencia.json')
SERIES = {'q1': 'Q1_Speech', 'q2': 'Q2_Salivation', 'q3': 'Q3_Swallowing', 'q4': 'Q4_Handwriting',
          'q6': 'Q6_Dressing_and_Hygiene', 'q7': 'Q7_Turning_in_Bed', 'q8': 'Q8_Walking',
          'q9': 'Q9_Climbing_Stairs', 'r1': 'disp', 'r2': 'R_2_Orthopnea'}


def _quiet(kind, value, tb):
    # Cap missatge d'error amb valors individuals.
    print('Error', kind.__name__, file=sys.stderr)


def slopes(bundle, d, key, column):
    # Pendent mensual per landmark amb la mateixa funció que el pipeline.
    out = []
    for sid, day in zip(d.subject_id, d.L):
        if key == 'pct':
            s = bundle['vcg_map'].get(sid)
            out.append(fp._pendent(s['t'], s['pct'], day) if s else np.nan)
        else:
            g = bundle['fr_map'][sid]
            out.append(fp._pendent(g.t.to_numpy(float), g[column].to_numpy(float), day))
    return np.asarray(out, float)


def med(x):
    x = np.asarray(x, float)
    return round(float(np.nanmedian(x)), 4) + 0.0  # evita -0.0


def main():
    sys.excepthook = _quiet
    bundle = fp.load_split_bundle(str(ROOT))
    assert len(bundle['pac']) == 7800
    out = {}
    for target in fp.JOINT_TARGETS:
        d = joint_landmarks(bundle, target)
        ref = {'n_landmarks': int(len(d)), 'n_pacients': int(d.subject_id.nunique()),
               'nivell': {}, 'pendent_mensual': {}}
        for key, col in SERIES.items():
            ref['nivell'][key] = med(d[col])
            ref['pendent_mensual'][key] = med(slopes(bundle, d, key, col))
        ref['nivell'].update(vc_pct=med(d.vc_pct), vc_l=med(d.vc_L), pes_kg=med(d.pes_kg),
                             pulse=med(d.pulse), resp_rate=med(d.resp_rate), edat=med(d.edat),
                             mesos_inici=med(d.mesos_inici))
        ref['pendent_mensual'].update(vc_pct=med(slopes(bundle, d, 'pct', None)), vc_l=med(d.pend_vc_L),
                                      pes_pct=med(d.pend_pes_pct))
        ref['proporcio'] = {'home': round(float(d.home.mean()), 3),
                            'inici_bulbar': round(float(d.inici_bulbar.mean()), 3)}
        out[target] = ref
        print(target, json.dumps(ref), flush=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')


if __name__ == '__main__':
    main()
