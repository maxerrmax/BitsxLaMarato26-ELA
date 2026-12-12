"""Servidor de l'app Alè. Executar des de l'arrel del repo:

    pip install fastapi uvicorn python-multipart
    uvicorn webapp.server:app --reload

Obre http://127.0.0.1:8000. Si falta data_proc/models/app/clinical.joblib, l'app funciona en mode demostració.
EINA DE RECERCA: dades sintètiques a la demo; no és un producte sanitari.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from src import inference as inf
from src.state_inference import predict_states

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / 'results' / 'anticipacio_app' / 'calibratge_estats.csv'
# Gravacions i puntuacions de veu: dins de data_proc/ (ignorat pel git). Mai al repo.
STORE = ROOT / 'data_proc' / 'app_store' / 'voice'
TASKS = ('phonationA', 'phonationE', 'phonationI', 'phonationO', 'phonationU', 'rhythmPA', 'rhythmTA', 'rhythmKA')
SAFE_ID = re.compile(r'^[A-Za-z0-9_-]{1,40}$')
INFO_WARNINGS = {'wideband_input'}  # avisos informatius, no de qualitat (docs/inferencia.md)
MAX_UPLOAD = 20 * 2**20  # per tasca; el límit de 60 s a 48 kHz estèreo són ~11 MiB
app = FastAPI(title='Alè')
# Codi d'accés opcional (variable d'entorn ALE_PIN). Si hi és, totes les rutes /api/ menys /api/health el demanen
# (capçalera X-Ale-Pin o ?pin= per als àudios). Evita que qualsevol amb l'enllaç del túnel escolti les gravacions.
# En una versió real, cada pacient i cada professional tindria el seu usuari.
PIN = os.environ.get('ALE_PIN') or None


@app.middleware('http')
async def no_stale_app(request, call_next):
    # La pàgina i els seus scripts canvien sovint: el navegador ha de comprovar si hi ha versió nova
    # (amb ETag) en lloc de fer servir una còpia antiga de la memòria cau després d'un git pull.
    response = await call_next(request)
    if request.url.path == '/' or request.url.path.endswith(('.js', '.html', '.css')):
        response.headers['Cache-Control'] = 'no-cache'
    return response


@app.middleware('http')
async def pin_gate(request, call_next):
    path = request.url.path
    if PIN and path.startswith('/api/') and path != '/api/health':
        given = request.headers.get('x-ale-pin') or request.query_params.get('pin') or ''
        if not secrets.compare_digest(given.encode(), PIN.encode()):
            return JSONResponse({'detail': 'Cal el codi d’accés'}, status_code=401)
    return await call_next(request)
app.mount('/static', StaticFiles(directory=Path(__file__).with_name('static')), name='static')  # Chart.js sense internet
# Variables de registre o de format: no expliquen res del pacient i a la consulta són constants.
HIDDEN = {'mes', 'state', 'escala_R', 'es_svc', 'dies_vc', 'dies_fvc'}


def _bundle():
    try:
        return inf._load('clinical')
    except FileNotFoundError:
        return None


@app.get('/')
def index():
    return FileResponse(Path(__file__).with_name('index.html'))


@app.get('/api/health')
def health():
    voice = (inf.MODELS / 'voice_aug.joblib').exists()
    return {'models': _bundle() is not None, 'voice': voice, 'pin': PIN is not None}


def _factors(model, x: pd.DataFrame, feats: list[str], top: int = 8) -> dict:
    """Contribucions SHAP (marge del model) de la transició des de l'estat inicial, mitjana dels mesos 1–12."""
    import xgboost as xgb
    rows = pd.concat([x[feats]] * 12, ignore_index=True)
    rows['mes'] = np.arange(1, 13)
    rows['state'] = 0
    contrib = model.get_booster().predict(xgb.DMatrix(rows), pred_contribs=True)  # (12, classes, n+1)
    mean = contrib.mean(axis=0)[:, :-1]
    names = list(rows.columns)
    out = {}
    for k, key in ((1, 'nut'), (2, 'resp')):
        pairs = [(n, float(v)) for n, v in zip(names, mean[k]) if n not in HIDDEN]
        out[key] = sorted(pairs, key=lambda p: -abs(p[1]))[:top]
    return out


def _calibration(target: str, risk12: list[float], version: int, visits: list[dict]):
    """Rang observat (Aalen–Johansen) dels decils fora de fold amb un risc predit semblant."""
    if not CALIB.exists():
        return None
    c = pd.read_csv(CALIB)
    if version not in (1, 2):
        return None
    fields = ('fvc_l', 'svc_l', 'svc_pct', 'pulse', 'resp_rate')
    scene = 'api' if any(v.get(k) is not None for v in visits for k in fields) else 'demo'
    name = 'sense_analitiques' if version == 2 else 'actual'
    c = c[(c.escenari == scene) & (c.model == name)]
    out = {}
    for k, key in ((1, 'nut'), (2, 'resp')):
        sub = c[(c.target == target) & (c.cause == k) & (c.month == 12)].sort_values('predicted')
        if sub.empty:
            continue
        i = int(np.abs(sub.predicted.to_numpy() - risk12[k - 1]).argmin())
        near = sub.iloc[max(0, i - 1): i + 2].observed
        out[key] = [float(near.min()), float(near.max())]
    return out


@app.post('/api/predict')
def predict(body: dict):
    b = _bundle()
    if b is None:
        raise HTTPException(503, 'Models no disponibles')
    target, case = body.get('target'), body.get('case')
    if target not in ('joint_proc', 'joint_nec'):
        raise HTTPException(400, 'Objectiu no vàlid')
    try:
        x = inf.visit_features(case)
    except ValueError as e:
        raise HTTPException(400, str(e))
    status = inf.target_status(case['visits'], target)
    if status != 'ok':
        rest = inf.remaining_event(x, case['visits'], target) if status == 'already_observed' else None
        return {'status': status, 'next': rest} if rest else {'status': status}
    feats = b['features']
    model = b['models'][target]['states']
    first, both, _, ever = predict_states(model, x, feats, ever=True)   # un sol model: coherent per construcció
    cif = [[0.0, 0.0, 0.0]] + [[float(first[0, m, k]) for k in (1, 2, 3)] for m in range(12)]
    # 'any': cada esdeveniment en 6 i 12 mesos, sigui el primer o el segon ([nutrició, respiració]).
    any_ = {str(h): [float(ever[0, h - 1, 0]), float(ever[0, h - 1, 1])] for h in (6, 12)}
    return {'status': 'ok', 'cif': cif, 'both': float(both[0, -1]), 'any': any_, 'factors': _factors(model, x, feats),
            'calib': _calibration(target, cif[12][:2], b['version'], case['visits']),
            'model': 'states', 'features': len(feats)}


_EXPLAIN: dict = {}  # el càlcul exacte triga uns segons; les dues vistes i els dos objectius el comparteixen


@app.post('/api/explain')
def explain(body: dict):
    """Valors d'Owen exactes sobre la probabilitat (src/interpretabilitat.py, docs/interpretabilitat.md)."""
    from src.interpretabilitat import explicar
    if _bundle() is None:
        raise HTTPException(503, 'Models no disponibles')
    target, case = body.get('target'), body.get('case')
    if target not in ('joint_proc', 'joint_nec'):
        raise HTTPException(400, 'Objectiu no vàlid')
    key = json.dumps(case, sort_keys=True)
    if key not in _EXPLAIN:
        try:
            _EXPLAIN[key] = explicar(case)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if len(_EXPLAIN) > 200:
            _EXPLAIN.pop(next(iter(_EXPLAIN)))
    r = _EXPLAIN[key]
    t = r[target]
    if t['status'] != 'ok':
        return {'status': t['status']}
    keys = ('nutrition_first', 'respiration_first')

    def block(b):
        if not b:
            return None
        return {'base': {h: [b['linia_base'][h][k] for k in keys] for h in ('6', '12')},
                'groups': [{'label': g['etiqueta'], 'detail': g.get('detall', ''),
                            'c': {h: [g['contribucio'][h][k] for k in keys] for h in ('6', '12')}}
                           for g in b['grups']],
                'text': {h: [b['text'][h][k] for k in keys] for h in ('6', '12')}}
    return {'status': 'ok', 'day': r['day'], 'previous_day': r['previous_day'],
            'actual': {h: [t['actual'][h][k] for k in keys] for h in ('6', '12')},
            'transversal': block(t.get('transversal')), 'longitudinal': block(t.get('longitudinal')),
            'missing': r['dades_absents']['variables']}


def _safe(value: str, what: str) -> str:
    if not SAFE_ID.match(value or ''):
        raise HTTPException(400, f'{what} no vàlid')
    return value


@app.post('/api/voice')
async def voice(patient: str = Form(...), phonationA: UploadFile = File(...), phonationE: UploadFile = File(...),
                phonationI: UploadFile = File(...), phonationO: UploadFile = File(...), phonationU: UploadFile = File(...),
                rhythmPA: UploadFile = File(...), rhythmTA: UploadFile = File(...), rhythmKA: UploadFile = File(...)):
    patient = _safe(patient, 'Pacient')
    files = dict(phonationA=phonationA, phonationE=phonationE, phonationI=phonationI, phonationO=phonationO,
                 phonationU=phonationU, rhythmPA=rhythmPA, rhythmTA=rhythmTA, rhythmKA=rhythmKA)
    with tempfile.TemporaryDirectory() as tmp:
        paths, seen = {}, {}
        for task, f in files.items():
            p = Path(tmp) / f'{task}.wav'
            data = await f.read(MAX_UPLOAD + 1)
            if len(data) > MAX_UPLOAD:
                raise HTTPException(413, f'La gravació {task} és massa gran')
            p.write_bytes(data)
            paths[task] = p
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen:
                raise HTTPException(422, f'Les gravacions {seen[digest]} i {task} són idèntiques: cal gravar cada tasca per separat')
            seen[digest] = task
        try:
            res = inf.predict_voice(paths, robust=True)
        except (ValueError, RuntimeError, OSError) as e:
            raise HTTPException(422, f'No s’han pogut analitzar les gravacions: {e}')
        # Només es guarda si l'anàlisi ha anat bé: el metge les podrà escoltar des de qualsevol dispositiu.
        now = datetime.now()
        session = now.strftime('%Y%m%d-%H%M%S') + '-' + secrets.token_hex(2)
        out = STORE / patient / session
        out.mkdir(parents=True, exist_ok=True)
        for task, p in paths.items():
            (out / f'{task}.wav').write_bytes(p.read_bytes())
    # wideband_input només informa que la freqüència de mostreig és >8 kHz (tots els navegadors graven a 44,1–48 kHz):
    # no és un problema de qualitat i no ha de fer la gravació "no comparable".
    bad = [t for t, q in res['quality'].items() if set(q.get('warnings', [])) - INFO_WARNINGS]
    meta = {'session': session, 'date': now.isoformat(timespec='seconds'), 'score': float(res['current_q3_le_2_score']),
            'quality_warnings': bad, 'model': res['model'], 'tasks': list(TASKS)}
    (out / 'meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    return meta


REVIEWS = STORE / 'reviews.json'


@app.get('/api/voice/reviews')
def voice_reviews():
    """Per pacient, quantes gravacions ha revisat el metge (l'alerta es manté fins que les revisa)."""
    return json.loads(REVIEWS.read_text(encoding='utf-8')) if REVIEWS.exists() else {}


@app.post('/api/voice/review')
def voice_review(body: dict):
    patient, n = _safe(body.get('patient'), 'Pacient'), body.get('n')
    if not isinstance(n, int) or n < 0:
        raise HTTPException(400, 'n no vàlid')
    data = voice_reviews()
    data[patient] = max(n, data.get(patient, 0))
    REVIEWS.parent.mkdir(parents=True, exist_ok=True)
    REVIEWS.write_text(json.dumps(data, indent=1), encoding='utf-8')
    return data


@app.get('/api/voice/history/{patient}')
def voice_history(patient: str):
    """Sessions guardades d'un pacient (puntuació, data i quines gravacions hi ha), de la més antiga a la més nova."""
    folder = STORE / _safe(patient, 'Pacient')
    out = []
    for meta in sorted(folder.glob('*/meta.json')) if folder.exists() else []:
        m = json.loads(meta.read_text(encoding='utf-8'))
        m['tasks'] = [t for t in TASKS if (meta.parent / f'{t}.wav').exists()]
        out.append(m)
    return out


@app.get('/api/voice/audio/{patient}/{session}/{task}')
def voice_audio(patient: str, session: str, task: str):
    if task not in TASKS:
        raise HTTPException(400, 'Tasca no vàlida')
    f = STORE / _safe(patient, 'Pacient') / _safe(session, 'Sessió') / f'{task}.wav'
    if not f.exists():
        raise HTTPException(404, 'Gravació no trobada')
    return FileResponse(f, media_type='audio/wav')


# ---------------------------------------------------------------------------------------------------
# Check-in setmanal des de casa: ALSFRS-R autoadministrat (Bakker 2020, doi:10.1136/jnnp-2019-321138),
# pes, tres símptomes d'alarma i un missatge opcional per a l'equip. Es guarda a data_proc/ (fora del git).
# L'app l'afegeix com una visita "de casa" sense espirometria: el model fa servir l'última CV coneguda.
CHECKIN = ROOT / 'data_proc' / 'app_store' / 'checkin'
ITEMS = ('q1', 'q2', 'q3', 'q4', 'q6', 'q7', 'q8', 'q9', 'r1', 'r2', 'r3')
ALARMS = ('ennuegar', 'cap_son', 'febre')


def _checkins(patient: str) -> list[dict]:
    f = CHECKIN / f'{_safe(patient, "Pacient")}.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else []


def _save_checkins(patient: str, data: list[dict]):
    CHECKIN.mkdir(parents=True, exist_ok=True)
    (CHECKIN / f'{patient}.json').write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')


@app.post('/api/checkin')
def checkin(body: dict):
    patient = _safe(body.get('patient'), 'Pacient')
    answers = body.get('answers') or {}
    if set(answers) != set(ITEMS) or any(not isinstance(answers[k], int) or not 0 <= answers[k] <= 4 for k in ITEMS):
        raise HTTPException(400, 'Respostes de l’ALSFRS-R incompletes o fora de 0–4')
    w = body.get('weight_kg')
    if w is not None and (not isinstance(w, (int, float)) or not 25 <= w <= 250):
        raise HTTPException(400, 'Pes no vàlid')
    alarms = {k: bool((body.get('alarms') or {}).get(k)) for k in ALARMS}
    message = str(body.get('message') or '')[:600]
    now = datetime.now()
    entry = {'id': now.strftime('%Y%m%d-%H%M%S') + '-' + secrets.token_hex(2), 'date': now.isoformat(timespec='seconds'),
             'answers': answers, 'weight_kg': w, 'alarms': alarms, 'message': message, 'reviewed': False,
             'by': 'caregiver' if body.get('by') == 'caregiver' else 'patient', 'voice_note': False}
    data = _checkins(patient) + [entry]
    _save_checkins(patient, data)
    return entry


@app.get('/api/checkin/{patient}')
def checkin_history(patient: str):
    return _checkins(patient)


# Nota de veu en lloc d'escriure el missatge (per a qui no pot escriure). No es transcriu: amb disàrtria el
# reconeixement de veu s'equivoca i podria canviar el que el pacient vol dir. El metge l'escolta.
@app.post('/api/checkin/voicenote')
async def checkin_voicenote(patient: str = Form(...), id: str = Form(...), audio: UploadFile = File(...)):
    patient, cid = _safe(patient, 'Pacient'), _safe(id, 'Check-in')
    data = await audio.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, 'La gravació és massa gran')
    if data[:4] != b'RIFF':
        raise HTTPException(400, 'Cal un fitxer WAV')
    entries = _checkins(patient)
    if not any(e['id'] == cid for e in entries):
        raise HTTPException(404, 'Check-in no trobat')
    folder = CHECKIN / 'notes' / patient
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{cid}.wav').write_bytes(data)
    for e in entries:
        if e['id'] == cid:
            e['voice_note'] = True
    _save_checkins(patient, entries)
    return {'ok': True}


@app.get('/api/checkin/voicenote/{patient}/{cid}')
def checkin_voicenote_audio(patient: str, cid: str):
    f = CHECKIN / 'notes' / _safe(patient, 'Pacient') / f'{_safe(cid, "Check-in")}.wav'
    if not f.exists():
        raise HTTPException(404, 'Nota no trobada')
    return FileResponse(f, media_type='audio/wav')


@app.post('/api/checkin/review')
def checkin_review(body: dict):
    patient, cid = _safe(body.get('patient'), 'Pacient'), str(body.get('id') or '')
    data = _checkins(patient)
    for e in data:
        if e['id'] == cid:
            e['reviewed'] = True
    _save_checkins(patient, data)
    return {'ok': True}


# Banc de veu: frases del pacient gravades mentre la veu és clara, per a un comunicador futur
# (message banking; Costello 2021, doi:10.1080/07434618.2021.2021554). No es puntuen ni entren a cap model.
BANK = ROOT / 'data_proc' / 'app_store' / 'voicebank'


def _bank_index(patient: str) -> list[dict]:
    f = BANK / _safe(patient, 'Pacient') / 'index.json'
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else []


@app.post('/api/voicebank')
async def voicebank_add(patient: str = Form(...), phrase: str = Form(...), audio: UploadFile = File(...)):
    patient = _safe(patient, 'Pacient')
    phrase = phrase.strip()[:200]
    if not phrase:
        raise HTTPException(400, 'Falta la frase')
    data = await audio.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, 'La gravació és massa gran')
    if data[:4] != b'RIFF':
        raise HTTPException(400, 'Cal un fitxer WAV')
    now = datetime.now()
    rid = now.strftime('%Y%m%d-%H%M%S') + '-' + secrets.token_hex(2)
    folder = BANK / patient
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f'{rid}.wav').write_bytes(data)
    index = [e for e in _bank_index(patient) if e['phrase'] != phrase]  # tornar a gravar una frase la substitueix
    index.append({'id': rid, 'phrase': phrase, 'date': now.isoformat(timespec='seconds')})
    (folder / 'index.json').write_text(json.dumps(index, ensure_ascii=False, indent=1), encoding='utf-8')
    return index[-1]


@app.get('/api/voicebank/{patient}')
def voicebank_list(patient: str):
    return _bank_index(patient)


@app.get('/api/voicebank/{patient}/{rid}')
def voicebank_audio(patient: str, rid: str):
    f = BANK / _safe(patient, 'Pacient') / f'{_safe(rid, "Gravació")}.wav'
    if not f.exists():
        raise HTTPException(404, 'Gravació no trobada')
    return FileResponse(f, media_type='audio/wav')


# Notes compartides entre el pacient i l'equip (es guarden a data_proc/, fora del git):
# - topics: el que el pacient vol parlar a la propera visita (ho escriu el pacient);
# - plan: els propers passos acordats a la visita, en llenguatge planer i sense xifres de risc (els comparteix el metge).
NOTES = ROOT / 'data_proc' / 'app_store' / 'notes'
NOTE_KINDS = ('topics', 'plan')


def _note_file(kind: str, patient: str) -> Path:
    if kind not in NOTE_KINDS:
        raise HTTPException(400, 'Tipus de nota no vàlid')
    return NOTES / kind / f'{_safe(patient, "Pacient")}.json'


@app.get('/api/notes/{kind}/{patient}')
def notes_get(kind: str, patient: str):
    f = _note_file(kind, patient)
    return json.loads(f.read_text(encoding='utf-8')) if f.exists() else {'date': None, 'items': []}


@app.post('/api/notes/{kind}/{patient}')
def notes_set(kind: str, patient: str, body: dict):
    f = _note_file(kind, patient)
    items = body.get('items')
    if not isinstance(items, list) or len(items) > 20 or not all(isinstance(t, str) for t in items):
        raise HTTPException(400, 'Llista no vàlida')
    out = {'date': datetime.now().isoformat(timespec='seconds'), 'items': [t.strip()[:300] for t in items if t.strip()]}
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
    return out
