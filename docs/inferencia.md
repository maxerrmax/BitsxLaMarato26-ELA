# R1 · Integració amb l'aplicació

Prototip de recerca. Servei local Python 3.12 a Linux, sense GPU ni accés a les cohorts. Descomprimeix el paquet privat de l'equip i executa des de l'arrel en un entorn net. Carrega només els models de confiança generats per l'equip. Mai acceptis fitxers joblib ni rutes arbitràries del client.

```bash
python -m pip install -r requirements-app.txt
python -m src.inference --case examples/visit.json
python -m src.inference --voice-dir /ruta/gravacions
```

Per connectar el backend, importa les funcions Python. Els models es carreguen una vegada per procés. Els errors de validació generen ValueError. L'exemple és fictici.

```python
import json
from pathlib import Path
from src.inference import predict, predict_voice

case = json.loads(Path("examples/visit.json").read_text())
result = predict(case)
for target in ("joint_nec", "joint_proc"):
    if result[target]["status"] == "ok":
        print(result[target]["clinical"]["6"])
```

## Visites

Envia només l'historial conegut fins a la consulta. Per mostrar una consulta antiga, retalla la llista en aquella data. Cada crida calcula l'última visita. El model es va avaluar amb visites seleccionades almenys cada 60 dies de separació durant els primers 24 mesos. L'ús amb intervals més curts no s'ha avaluat específicament.

- age_at_first en anys, sex opcional Female o Male, bulbar_onset booleà opcional i onset_day opcional en dies respecte a la primera visita (negatiu o zero).
- visits comença a day 0 i creix estrictament. Per a cada visita calen q1, q2, q3 (parla, salivació, deglució), r1, r2, r3 (dispnea, ortopnea, insuficiència respiratòria) amb enters ALSFRS-R de 0 a 4 i tube booleà que indica si ja hi ha sonda. Afegir antecedents a la primera visita si escau.
- Opcionalment q4, q6, q7, q8, q9, weight_kg, fvc_l, svc_l en litres, fvc_pct, svc_pct en percentatge predit (74, no 0,74), pulse i resp_rate per minut. Omet valors desconeguts o utilitza null. Les analítiques queden absents en aquest adaptador. Les mètriques de la cohort completa no validen específicament aquest patró de dades absents.
- joint_nec compara Q3 ≤ 2 amb capacitat vital < 50%. joint_proc compara sonda inferida (tube o Q3 ≤ 1) amb suport ventilatori inferit (r3 ≤ 3). Les etiquetes són aproximacions. Si ja s'ha observat un dels dos esdeveniments del parell, status és already_observed. Sense percentatge de capacitat vital en tot l'historial, joint_nec pot retornar missing_vc_pct. No representis cap d'aquests estats com a risc zero.
- Amb status ok, clinical conté horitzons "3", "6", "12" en mesos. nutrition_first, respiration_first, death_first i event_free són probabilitats de 0 a 1 que sumen 1. La mort es refereix a la mort abans dels altres dos esdeveniments. Totes les xifres surten del mateix model de cinc estats (`model: "states"`). states_both_12m és la probabilitat d'assolir tots dos esdeveniments en un any; per construcció no supera nutrition_first + respiration_first, i no se suma a les quatre categories. any_order conté, per als mateixos horitzons, nutrition i respiration: la probabilitat de cada esdeveniment abans de l'horitzó, sigui el primer o el segon. No sumen 1 (nutrition + respiration = nutrition_first + respiration_first + tots dos). Validació: bloc L de `results/xifres_presentacio.md`. Si ja consta una sola de les dues fites (status already_observed), next dona el risc de l'altra (risk i death_first a 3, 6 i 12 mesos) amb el model d'un sol esdeveniment de `single_form.joblib` (`python -m experiments.export_app --separats`), perquè el de cinc estats no cobreix aquestes visites. Validació: bloc M. El paquet actiu és `clinical_form.joblib` (45 variables, sense analítiques) si existeix, i si no `clinical.joblib` (53). No s'ofereix data d'intervenció, llindar d'alerta ni recomanació clínica.

## Veu

predict_voice rep un diccionari amb claus phonationA, phonationE, phonationI, phonationO, phonationU, rhythmPA, rhythmTA i rhythmKA, i rutes locals privades a fitxers WAV d'una única persona. La CLI espera els mateixos noms amb extensió .wav. Utilitza l'entorn sense librosa, com a l'entrenament. No utilitzis l'àudio d'una sola vocal per emplenar les altres tasques. Evita registrar àudios o identificadors als logs.

current_q3_le_2_score és una puntuació transversal de 0 a 1 en ELA. No és un diagnòstic ni un risc futur calibrat. No l'introdueixis com a Q3 de la visita. El pont experimental queda fora de la inferència.

## Opció de veu robusta · V5

El paquet R1_audio_v2 conserva V0 per defecte. Per provar V5 des del backend utilitza `predict_voice(paths, robust=True)`. Amb la CLI:

```bash
python -m src.inference --voice-dir /ruta/gravacions --robust
```

V5 s'ha entrenat amb una còpia sorollosa de cada exemple d'entrenament. En inferència no s'afegeix soroll. Només s'ajusta la banda per a entrades amb freqüència de mostreig superior a 8 kHz. Es mantenen `research_only` i `current_q3_le_2_score`. Els nous camps són `model` i `quality`, amb una entrada per tasca.

- Rebutja WAV buits, constants o no finits, freqüències fora de 8–96 kHz, més de dos canals, durada superior a 60 s i rutes repetides. Limita la mida de pujada al servidor abans de descodificar.
- `low_level`, `very_short`, `clipped` i `dc_offset` són avisos tècnics orientatius. Revisa la gravació abans d'interpretar el resultat. `wideband_input` és informatiu. `contrast_db` és el contrast entre nivells dels marcs, no una mesura real de la relació senyal-soroll.
- `few_onsets` i `low_voiced_fraction` indiquen poca activitat detectada. No verifiquen el fonema, ni impliquen que la persona ho hagi fet malament. No utilitzar-los com a etiqueta clínica.
- El resultat de veu continua separat de les estimacions longitudinals. L'avaluació davant del soroll és sintètica.
