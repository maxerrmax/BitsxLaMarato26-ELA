"""Inferència per a recerca. Es pot executar sense cohort, etiquetes ni identificadors de pacients."""
import argparse
import json
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import features_pipeline as fp
from src import voice_features as vf
from src.state_inference import predict_states
from src.audio_quality import inspect_wav, match_source_band

MODELS = Path(__file__).resolve().parents[1]/'data_proc/models/app'
ITEMS = dict(zip(('q1','q2','q3','q4','q6','q7','q8','q9','r1','r2'), fp.ITEMS_X, strict=True))
MEASURES = {'weight_kg':(25,250),'fvc_l':(.2,8),'svc_l':(.2,8),'fvc_pct':(5,200),
            'svc_pct':(5,200),'pulse':(20,250),'resp_rate':(6,60)}


@lru_cache(maxsize=3)
def _load(name):
    if name == 'clinical' and (MODELS/'clinical_form.joblib').is_file():
        return joblib.load(MODELS/'clinical_form.joblib')
    if name == 'single':
        return joblib.load(MODELS/'single_form.joblib')
    return joblib.load(MODELS/(name+'.joblib'))


def number(value, lower, upper, key):
    if type(value) not in (int,float) or not lower <= value <= upper:
        raise ValueError(f'Valor de {key} no vàlid, cal un valor entre {lower} i {upper}')
    return value


def visit_features(case):
    if not isinstance(case,dict) or set(case)-{'age_at_first','sex','bulbar_onset','onset_day','visits'}:
        raise ValueError('Les claus del cas no són vàlides')
    visits = case.get('visits')
    if not isinstance(visits,list) or not visits:
        raise ValueError('Cal una llista de visites no buida')
    age = number(case.get('age_at_first'),18,100,'age_at_first')
    onset = case.get('onset_day')
    if onset is not None:
        number(onset,-36525,0,'onset_day')
    sex, bulbar = case.get('sex'), case.get('bulbar_onset')
    if sex not in (None,'Male','Female') or (bulbar is not None and type(bulbar) is not bool):
        raise ValueError('Valor no vàlid de sex o bulbar_onset')
    previous = -1
    for v in visits:
        if not isinstance(v,dict) or set(v)-set(ITEMS)-set(MEASURES)-{'day','tube','r3'}:
            raise ValueError('La visita conté camps inesperats')
        day = v.get('day')
        if type(day) is not int or day<=previous or (previous<0 and day!=0):
            raise ValueError('Els dies han de començar a zero i créixer estrictament')
        previous = day
        if type(v.get('tube')) is not bool:
            raise ValueError('El camp tube ha de ser booleà')
        for k in set(ITEMS)|{'r3'}:
            if k in ('q1','q2','q3','r1','r2','r3') or v.get(k) is not None:
                if type(v.get(k)) is not int or not 0<=v[k]<=4:
                    raise ValueError(f'Valor de {k} no vàlid, cal un enter de 0 a 4')
        for k, limits in MEASURES.items():
            if v.get(k) is not None:
                number(v[k], *limits, k)
    if previous > fp.MAX_LANDMARK*fp.MES:
        raise ValueError('La visita supera els 24 mesos d’entrenament')
    frame = pd.DataFrame(visits).rename(columns={'day':'t', **ITEMS})
    frame = frame.reindex(columns=['t',*ITEMS.values(),*MEASURES]).astype(float)
    frame['es_R'] = 1.
    frame['bulbar3'] = frame[fp.ITEMS_X[:3]].sum(axis=1)
    frame['motor'] = frame[fp.ITEMS_X[3:8]].sum(axis=1,min_count=5)
    b = {k:{} for k in ('labs_map','arm_map','ril_map','ee_map','t_ae_gastro','t_ae_vni')}
    b['pac'] = pd.DataFrame([dict(t0=0, edat=age, sexe=sex, inici_bulbar=bulbar,
        onset_delta=onset, diagnosis_delta=np.nan, fold=-1, t_ult_alsfrs=previous)])
    b['fr_map'] = {0:frame}
    def series(data,cols):
        return {} if data.empty else {0:{k:data[k].to_numpy(float) for k in ['t',*cols]}}
    for name, key in [('pulse_map','pulse'),('rr_map','resp_rate')]:
        b[name] = series(frame.dropna(subset=[key]),[key])
    wt = frame.dropna(subset=['weight_kg']).rename(columns={'weight_kg':'kg'}).assign(bmi=np.nan)
    b['vsg_map'] = series(wt,['kg','bmi'])
    vc = []
    for flag, kind in enumerate(['fvc','svc']):
        part = frame[['t',kind+'_l',kind+'_pct']].copy()
        part.columns = ['t','L','pct']
        vc.append(part.dropna(subset=['L','pct'],how='all').assign(es_svc=flag))
    b['fvg_map'] = series(vc[0],['L','pct'])
    combined = pd.concat(vc).groupby('t',as_index=False).agg(L=('L','max'),pct=('pct','max'),es_svc=('es_svc','min'))
    b['vcg_map'] = series(combined,['L','pct','es_svc'])
    return fp.build_landmarks(b,None)


SINGLE = {'joint_proc': ('gastro_proc', 'vni_proc'), 'joint_nec': ('deglucio2', 'vc50')}


def observed_events(visits, target):
    """(nutrició ja observada, respiració ja observada, hi ha alguna CV en %)."""
    # L'etiquetatge agrupa FVC i SVC del mateix dia pel màxim disponible.
    vc = [max(pcts) for v in visits
          if (pcts := [v[k] for k in ('fvc_pct', 'svc_pct') if v.get(k) is not None])]
    if target == 'joint_proc':
        return any(v['tube'] or v['q3'] <= 1 for v in visits), any(v['r3'] <= 3 for v in visits), bool(vc)
    return any(v['q3'] <= 2 for v in visits), any(t < 50 for t in vc), bool(vc)


def target_status(visits, target):
    nut, resp, has_vc = observed_events(visits, target)
    if nut or resp:
        return 'already_observed'
    return 'missing_vc_pct' if target == 'joint_nec' and not has_vc else 'ok'


def remaining_event(x, visits, target):
    """Si ja consta una sola de les dues fites, risc de l'altra amb el model d'un sol esdeveniment (contra la
    mort). El model de cinc estats no cobreix aquestes visites. Validació: experiments/exp12_separats.py."""
    nut, resp, has_vc = observed_events(visits, target)
    if nut == resp or not (MODELS/'single_form.joblib').is_file():
        return None
    k = 0 if resp else 1                      # l'esdeveniment que encara no ha passat
    out = dict(observed='respiration' if resp else 'nutrition', event='nutrition' if resp else 'respiration',
               model='single')
    if target == 'joint_nec' and k == 1 and not has_vc:
        return dict(out, status='missing_vc_pct')
    bundle = _load('single')
    c = fp.cif(bundle['models'][SINGLE[target][k]], x, bundle['features'], n_classes=3)[0]
    out.update(status='ok', risk={str(h): float(c[h-1, 1]) for h in (3, 6, 12)},
               death_first={str(h): float(c[h-1, 2]) for h in (3, 6, 12)})
    return out


def predict(case):
    x = visit_features(case)
    visits = case['visits']
    bundle = _load('clinical')
    result = {'version':bundle['version'], 'research_only':True,'day':visits[-1]['day']}
    for target, models in bundle['models'].items():
        status = target_status(visits, target)
        if status != 'ok':
            result[target] = {'status': status}
            if status == 'already_observed' and (rest := remaining_event(x, visits, target)):
                result[target]['next'] = rest
            continue
        # Totes les xifres surten del mateix model de cinc estats: així P(tots dos) <= P(algun primer esdeveniment).
        p, both, _, ever = predict_states(models['states'],x,bundle['features'],ever=True)
        p, both, ever = p[0], both[0], ever[0]
        horizons, any_order = {}, {}
        for h in (3,6,12):
            _,n,r,m = p[h-1]
            horizons[str(h)] = dict(nutrition_first=float(n),respiration_first=float(r),
                                   death_first=float(m),event_free=float(1-n-r-m))
            # Cada esdeveniment abans de h mesos, sigui el primer o el segon (exp11_marginal_r1r2). No sumen 1:
            # nutrition + respiration = nutrition_first + respiration_first + tots dos.
            any_order[str(h)] = dict(nutrition=float(ever[h-1,0]),respiration=float(ever[h-1,1]))
        result[target] = dict(status='ok',model='states',clinical=horizons,any_order=any_order,
                              states_both_12m=float(both[-1]))
    return result


def predict_voice(paths, *, robust=False):
    """paths associa cada tasca a un fitxer WAV local de confiança. No admet URL remots."""
    tasks = vf.VOWEL_TASKS+vf.DDK_TASKS
    if set(paths)!=set(tasks):
        raise ValueError('Calen les vuit tasques de VOC-ALS')
    if len({Path(p).resolve() for p in paths.values()}) != len(tasks):
        raise ValueError('Cada tasca necessita un fitxer propi')
    bundle = _load('voice_aug' if robust else 'voice')
    if bundle['librosa'] != vf._HAS_LIBROSA:
        raise RuntimeError('El motor de processament del senyal difereix del de l’entrenament')
    rows, quality = [], {}
    for task in tasks:
        kind = 'vowel' if task in vf.VOWEL_TASKS else 'ddk'
        check = inspect_wav(paths[task])
        quality[task] = check
        y,_ = vf._load_audio_mono(str(paths[task]))
        if robust:
            y = match_source_band(y,check['sample_rate'])
        row = dict(ID='sample', task=task, task_type=kind, **vf.extract_signal(y,kind))
        if kind=='ddk' and row['ddk_n_syllables']<2:
            check['warnings'].append('few_onsets')
        if kind=='vowel' and row['voiced_frac']<.1:
            check['warnings'].append('low_voiced_fraction')
        if not np.isfinite(row['mpt_voiced_s']) or row['mpt_voiced_s']<=0:
            raise ValueError('No hi ha cap senyal actiu a '+task)
        rows.append(row)
    data,_ = vf._aggregate_participant_features(pd.DataFrame(rows))
    x = data[bundle['cols']].replace([np.inf,-np.inf],np.nan).to_numpy(float)
    return dict(research_only=True, model='V5' if robust else 'V0', quality=quality,
                current_q3_le_2_score=float(bundle['model'].predict_proba(x)[0,1]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument('--case',type=Path,metavar='FITXER',help='Cas clínic en format JSON')
    args.add_argument('--voice-dir',type=Path,metavar='DIRECTORI',help='Carpeta amb els vuit enregistraments WAV')
    parser.add_argument('--robust',action='store_true',help='Utilitza el model de veu entrenat amb dades augmentades i ajusta l’amplada de banda')
    a = parser.parse_args()
    if a.robust and not a.voice_dir:
        parser.error('L’opció --robust requereix --voice-dir')
    response = predict(json.loads(a.case.read_text())) if a.case else predict_voice(
        {k:a.voice_dir/(k+'.wav') for k in vf.VOWEL_TASKS+vf.DDK_TASKS}, robust=a.robust)
    print(json.dumps(response,indent=2,allow_nan=False))
