# Model Principal Clínic (Cinc Estats · PRO-ACT)

Documentació tècnica del model longitudinal principal d'**Alè**, implementat a [`src/01_etiquetes.py`](../src/01_etiquetes.py), [`src/features_pipeline.py`](../src/features_pipeline.py), [`experiments/exp6_states.py`](../experiments/exp6_states.py), [`experiments/export_app.py`](../experiments/export_app.py), [`src/state_inference.py`](../src/state_inference.py) i [`src/inference.py`](../src/inference.py).

---

## 1. Com funciona el model

### Cohort i partició
- **Dades d'entrenament i test:** cohort **PRO-ACT** (**9.751 pacients** amb visites ALSFRS), partida estrictament per pacient (`subject_id`): **7.800 pacients** d'entrenament (5 folds de validació creuada) i **1.951 pacients** de test reservat (*hold-out*).

### Model de Markov de cinc estats en temps discret (XGBoost)
En lloc de tenir models separats que es puguin contradir entre ells, **Alè** utilitza **un sol model de cinc estats** per a cada parell d'objectius (`joint_proc` i `joint_nec`), entrenat amb un classificador **XGBoost multiclasse** (`max_depth=4`, `reg_lambda=10.0`, `learning_rate=0.05`, `n_estimators=250`, `min_child_weight=100`, `subsample=0.8`, `colsample_bytree=0.8`; `make_xgb_joint` a [`src/train_final.py`](../src/train_final.py)) sobre dades expandides mes a mes (`mes = 1..12`):

- **Els 5 estats:**
  - `0`: **Sense cap fita** (estat inicial a cada visita *landmark*).
  - `1`: **Nutrició primer** (esperant respiració o mort).
  - `2`: **Respiració primer** (esperant nutrició o mort).
  - `3`: **Totes dues fites assolides** (estat absorbent).
  - `4`: **Mort** (estat absorbent).
- **Transicions mensuals:** el model prediu la distribució de probabilitat de transició mensual sobre 4 sortides (`0 = permanència`, `1 = nutrició`, `2 = respiració`, `3 = mort`), condicionada a les variables del pacient, el `mes` (`1..12`) i l'`state` actual (`0, 1, 2`).
- **Propagació coherent (`predict_states` i `propagate` a [`src/state_inference.py`](../src/state_inference.py)):**
  El càlcul es fa en dos passos:
  1. **Matriu de transicions mensuals `h` (`predict_states`):** per a cada mes `j ∈ {1..12}` i cada estat no absorbent `s ∈ {0, 1, 2}`, el model XGBoost prediu la distribució de transició cap a `k ∈ {0 = permanència, 1 = nutrició, 2 = respiració, 3 = mort}`. Quan `s = 1` (ja té nutrició) es posa `p[:, 1] = 0` i es renormalitza; quan `s = 2` (ja té respiració) es posa `p[:, 2] = 0` i es renormalitza. Això genera `h[s, pacient, j, k]`.
  2. **Propagació mes a mes (`propagate`):** mantenim un vector de massa sobre els 5 estats que comença a `mass = [1, 0, 0, 0, 0]` (100% a l'estat `0`). A cada mes `j` (`0..11`), calculem els fluxos `flows[s, k] = mass[s] * h[s, j, k]` i actualitzem:
     - `mass[0] ← flows[0, 0]` *(segueix sense cap fita)*
     - `mass[1] ← flows[0, 1] + flows[1, 0]` *(entra a nutrició primer des de `0`, o s'hi manté)*
     - `mass[2] ← flows[0, 2] + flows[2, 0]` *(entra a respiració primer des de `0`, o s'hi manté)*
     - `mass[3] ← mass[3] + flows[1, 2] + flows[2, 1]` *(estat absorbent **totes dues**: nutrició→respiració + respiració→nutrició)*
     - `mass[4] ← mass[4] + Σ_s flows[s, 3]` *(estat absorbent **mort**)*

  D'aquesta única propagació en surten totes les xifres sense contradiccions ([`src/inference.py`](../src/inference.py)):
  1. **Què arribarà abans i quan** (3, 6 i 12 mesos): registrem les sortides des de l'estat `0` (`first[j, k] = flows[0, k]`) i en fem la suma acumulada (`first.cumsum`). Així `nutrition_first`, `respiration_first`, `death_first` (mort abans de cap fita) i `event_free` (`mass[0]`) sumen `1` exactament.
  2. **Totes dues fites en un any (`states_both_12m`):** és directament `mass[3]` al mes 12. Per construcció sempre compleix `states_both_12m ≤ nutrition_first + respiration_first`.
  3. **Risc marginal en qualsevol ordre (`any_order`):** registrem les arribades com a segon esdeveniment (`second[j, 0] = flows[2, 1]` i `second[j, 1] = flows[1, 2]`) i sumem acumulativament primer + segon esdeveniment (`first[:, :, 1:3] + second.cumsum`). Per construcció es compleix `nutrition + respiration = nutrition_first + respiration_first + both`.

### Quan ja consta una primera fita (`single_form.joblib`)
El model de cinc estats parteix de visites sense cap fita (`state = 0`). Si un pacient ja arriba a consulta amb una de les dues fites assolida (`status == "already_observed"`), s'activa un model específic d'un sol esdeveniment contra la mort (`gastro_proc`, `vni_proc`, `deglucio2`, `vc50`, exportat amb `experiments/export_app.py --separats` sobre les mateixes 45 variables) per estimar el risc de la segona fita a 3, 6 i 12 mesos.

---

## 2. Com fem l'etiquetatge i evitem fuites de dades

Construïm dos parells d'etiquetes paral·lels ([`src/01_etiquetes.py`](../src/01_etiquetes.py), [`src/features_pipeline.py`](../src/features_pipeline.py), [`experiments/exp6_data.py`](../experiments/exp6_data.py)):

| Objectiu | Fita de Nutrició | Fita de Respiració | Mort (risc competitiu) |
|---|---|---|---|
| **Procediment (`joint_proc`)** | `gastro_proc`: `Q5b` informat sense `Q5a`, o `Q3_Swallowing ≤ 1` (refinat amb dates exactes d'`ADVERSEEVENTS` per gastrostomia/PEG). | `vni_proc`: `R_3_Respiratory_Insufficiency ≤ 3` (ALSFRS-R) o `Q10_Respiratory ≤ 1` (ALSFRS antiga). | `Death_Days` de `DEATHDATA`. |
| **Necessitat (`joint_nec`)** | `deglucio2`: `Q3_Swallowing ≤ 2` (necessitat de canvis de consistència). | `vc50`: capacitat vital (`FVC%` o `SVC%`, màxim del dia) `< 50%` del predit. | `Death_Days` de `DEATHDATA`. |

### Censura per intervals i *landmarks*
- **Censura per intervals:** cada esdeveniment queda acotat entre l'última visita sense l'esdeveniment (`tlo`) i la primera visita amb l'esdeveniment (`thi`), assignant el temps al punt mig `(tlo + thi) / 2` (`censor_mode = "mid"`, o la data exacta d'`ADVERSEEVENTS` si és anterior).
- **Visites *landmark* (`L`):** per a cada pacient s'agafen visites separades com a mínim `60` dies (`SEP_LANDMARK`) dins els primers `24` mesos (`MAX_LANDMARK`), **estrictament anteriors** a `tlo`, `T_ev` i la mort (`Td`).
- **Prevenció de fuites (vegeu [`docs/metodologia_etiquetes_i_fuites.md`](metodologia_etiquetes_i_fuites.md)):**
  - Tots els pendents i estadístics es calculen **només amb visites `≤ L`**.
  - En el segon esdeveniment (`after`, `next`), si el primer esdeveniment passa al mes `start`, s'afegeixen files mensuals des de `start + 1` fins a `finish` (o mes 12) amb `state = causa` (`1` o `2`).

---

## 3. Features de PRO-ACT: què ens donen, què descartem i què afegim

### A. Quins features ens donen les taules de PRO-ACT i què representen
- **`F_PROACT_ALSFRS`:** puntuacions funcionals (0–4) de parla (`Q1`), salivació (`Q2`), deglució (`Q3`), motricitat fina (`Q4`, `Q5a/Q5b`, `Q6`), motricitat grossa (`Q7`, `Q8`, `Q9`) i respiració (`Q10` a l'escala antiga; `R_1_Dyspnea`, `R_2_Orthopnea`, `R_3_Respiratory_Insufficiency` a l'ALSFRS-R).
- **`F_PROACT_FVC` i `F_PROACT_SVC`:** capacitat vital forçada i lenta (litres, `%` del predit, valor normal).
- **`F_PROACT_VITALSIGNS`:** pes, alçada, pols, freqüència respiratòria, pressió arterial, temperatura.
- **`F_PROACT_DEMOGRAPHICS`:** edat, sexe, ètnia/raça.
- **`F_PROACT_ALSHISTORY`:** lloc d'inici (`Bulbar` vs `Limb/Spine`), dies fins a l'inici de símptomes (`Onset_Delta`) i diagnòstic (`Diagnosis_Delta`).
- **`F_PROACT_ELESCORIAL`, `F_PROACT_RILUZOLE`, `F_PROACT_TREATMENT`, `F_PROACT_LABS`:** criteris diagnòstics, ús de riluzole, branca d'assaig i analítiques de sang.

### B. Quins features descartem (i per què)
1. **Per fuita directa d'etiqueta:**
   - `Q5a_Cutting_without_Gastrostomy`, `Q5b_Cutting_with_Gastrostomy`, `R_3_Respiratory_Insufficiency`, `Q10_Respiratory` (aquesta última només s'usa com a valor de `disp` quan falta `R_1`, mai com a indicador d'insuficiència respiratòria).
2. **Per artefactes d'assaig o redundància (`DROP` a [`experiments/exp5_bulbar.py`](../experiments/exp5_bulbar.py)):**
   - `branca_activa`, `mesos_estudi`, `n_visites` (metadades pròpies d'un assaig clínic que no existeixen a la consulta real).
   - `riluzole`, `el_escorial_def`, `retard_diag`, `bmi`, `bmi_canvi_pct` (descartades al model clínic `BASE` de 53 variables).
3. **Analítiques descartades per al model de l'app (`LABS` a [`experiments/anticipacio_app.py`](../experiments/anticipacio_app.py)):**
   - `creatinine`, `pend_creatinine`, `albumin`, `bicarbonate`, `pend_bicarbonate`, `chloride`, `hemoglobin`, `bicarb_chlor_ratio` (8 variables). S'eliminen per generar el paquet **`FORM` (45 variables, `clinical_form.joblib`)**, de manera que l'app funciona només amb dades de consulta i domicili sense requerir analítiques de sang.
4. **Ocultes a l'explicabilitat (`HIDDEN` a [`webapp/server.py`](../webapp/server.py)):**
   - `mes`, `state`, `escala_R`, `es_svc`, `dies_vc`, `dies_fvc` (variables de format o índex temporal que no expliquen l'estat clínic del pacient).

### C. Quins features afegim (les 45 variables de `FORM` a `clinical_form.joblib`)
A [`src/features_pipeline.py`](../src/features_pipeline.py) construïm 45 predictors (més `mes` i `state` en expandir):
- **Ítems i subescales ALSFRS (14):** `Q1_Speech`, `Q2_Salivation`, `Q3_Swallowing`, `Q4_Handwriting`, `Q6_Dressing_and_Hygiene`, `Q7_Turning_in_Bed`, `Q8_Walking`, `Q9_Climbing_Stairs`, `disp` (`R_1_Dyspnea` o `Q10`), `R_2_Orthopnea`, `bulbar3` (`Q1+Q2+Q3`), `motor` (`Q4+Q6+Q7+Q8+Q9`), `bulbar_ratio` (`bulbar3 / (bulbar3 + motor)`), `escala_R`.
- **Trajectòries i acceleracions (9, calculades estrictament amb visites `≤ L`):**
  - Pendents globals (unitats/mes): `pend_bulbar`, `pend_motor`, `pend_Q3`, `pend_disp`.
  - Pendents recents (finestra darrers 120 dies): `pend_bulbar_90d`, `pend_motor_90d`.
  - Acceleracions (pendent recent − global): `accel_bulbar`, `accel_motor`.
  - Velocitat acumulada des de l'inici: `dfs_inici` = `(32 - (bulbar3 + motor)) / mesos_inici`.
- **Funció respiratòria — FVC i VC unificat FVC+SVC (12):**
  - `fvc_L`, `fvc_pct`, `fvc_rel` (ràtio respecte a la primera FVC), `pend_fvc_L`, `dies_fvc`.
  - `vc_L`, `vc_pct`, `vc_rel`, `pend_vc_L`, `pend_vc_90d`, `dies_vc`, `es_svc` (indica si prové d'SVC).
- **Pes i constants vitals (6):**
  - `pes_kg`, `pes_canvi_pct` (% de canvi respecte al primer pes), `pend_pes_pct`, `resp_rate`, `pend_resp_rate`, `pulse`.
- **Demografia i història (4):**
  - `edat` (actualitzada a la data de la visita `L`), `home` (`1` home, `0` dona), `inici_bulbar`, `mesos_inici`.

---

## 4. Com usem el model a l'app (`Alè`)

1. **Càrrega i validació ([`src/inference.py`](../src/inference.py), [`webapp/server.py`](../webapp/server.py)):**
   - El servidor FastAPI carrega `clinical_form.joblib` (45 variables) i `single_form.joblib`.
   - `visit_features(case)` valida estrictament els rangs clínics, comprova que els dies comencin a `0` i creixin, i que no superin els `24` mesos d'entrenament, reconstruint tot el bloc longitudinal fins a l'última visita.
2. **Predicció (`POST /api/predict`):**
   - Comprova `target_status(visits, target)`:
     - Si `ok`: executa `predict_states` i retorna la corba mes a mes (`cif`), `both` (probabilitat d'assolir totes dues fites a 12 mesos), `any` (risc marginal a 6 i 12 mesos), `factors` (SHAP de l'estat 0) i `calib` (rang observat Aalen–Johansen en decils semblants).
     - Si `already_observed`: activa `remaining_event` amb `single_form.joblib` per donar el risc de la segona fita.
     - Si falta capacitat vital en `joint_nec`: retorna `missing_vc_pct` (mai risc zero).
3. **Explicabilitat exacta (`POST /api/explain`):**
   - Crida [`src/interpretabilitat.py`](../src/interpretabilitat.py) per calcular **valors d'Owen exactes** agrupats per dominis clínics (deglució, parla, funció motora, capacitat vital, pes, etc.), garantint que les contribucions sumin exactament el risc predit amb error zero.
4. **Telemonitoratge entre visites:**
   - Quan el pacient envia un qüestionari ALSFRS-R o pes des de casa (*check-in*), s'incorpora a l'historial de visites i l'app recalcula el risc automàticament sense esperar la següent visita presencial.


---

## 5. Exemple complet: com s'entrena (landmarks + Markov + XGBoost) i com s'usa amb un pacient

> **Per què combinació Markov + XGBoost?** En un model de Markov clàssic, les probabilitats de saltar d'un estat a un altre són números fixos iguals per a tothom. Aquí, **XGBoost calcula aquestes probabilitats de transició mensual personalitzades** per a cada pacient, cada `mes` (`1..12`) i cada `state` (`0, 1, 2`), i la cadena de Markov (`propagate`) les fa avançar mes a mes pels 5 estats.

### Part A: Entrenament amb un pacient de PRO-ACT (exemple il·lustratiu)
Suposem el pacient **`P1`** de la cohort d'entrenament, amb visites cada 30 dies:
- **Dia 0 fins al 150:** `Q3_Swallowing = 3`, `R_3 = 4` (sense gastrostomia ni VNI).
- **Dia 180:** `Q3_Swallowing = 1` → es detecta `gastro_proc` (`causa = 1`) entre `tlo = 150` i `thi = 180`. Punt mig: **`T_ev1 = 165` dies** (~5,4 mesos des del dia 0).
- **Dia 270:** `R_3 = 3` → es detecta `vni_proc` (`causa = 2`) entre `240` i `270`. Punt mig: **`T_ev2 = 255` dies** (~8,4 mesos des del dia 0).

1. **Creació de *landmarks* (`L`):** convertim cada visita vàlida (separades ≥ `60` dies i estrictament anteriors a l'esdeveniment, `L ≤ 150`) en un nou punt de partida:
   - **`L = 0`:** features calculats només amb la visita del dia `0`. Des d'aquí, `T = 165 / 30,44 = 5,42` mesos (`causa = 1`) i `after = 8,38` mesos (`next = 2`).
   - **`L = 60`:** features calculats amb visites `0, 30, 60` (ja inclou pendents). Des d'aquí, `T = (165 - 60) / 30,44 = 3,45` mesos (`causa = 1`) i `after = 6,41` mesos (`next = 2`).
   - **`L = 120`:** features calculats amb visites `0..120`. Des d'aquí, `T = 1,48` mesos (`causa = 1`) i `after = 4,44` mesos (`next = 2`).
   - *(La visita del dia `180` ja queda fora perquè l'esdeveniment ja ha passat.)*

2. **Expansió mensual per entrenar l'XGBoost (`fit_states`):** agafem el *landmark* **`L = 60`** (`ceil(T) = 4`, `ceil(after) = 7`) i el desglossem en 7 files (totes amb les 45 variables calculades fins al dia `60`):

| `mes` | `state` (on és) | `y` (què passa aquest mes) | Significat |
|---:|---:|---:|---|
| 1 | `0` | `0` | Sense fites → segueix igual |
| 2 | `0` | `0` | Sense fites → segueix igual |
| 3 | `0` | `0` | Sense fites → segueix igual |
| **4** | `0` | **`1`** | **Salta a nutrició (`causa = 1`)** |
| 5 | `1` | `0` | Ja té nutrició → segueix sense VNI |
| 6 | `1` | `0` | Ja té nutrició → segueix sense VNI |
| **7** | `1` | **`2`** | **Salta a respiració / VNI (`next = 2`)** |

Tot s'ajunta en una única taula amb les 45 variables + `mes` + `state`, i entrenem **un sol XGBoost de 4 classes (`0, 1, 2, 3`)**.

### Part B: Ús a l'app amb un pacient nou (exemple il·lustratiu)
Arriba a consulta un pacient nou amb dues visites:
- **Dia 0:** `Q3 = 4`, `bulbar3 = 11`, `fvc_pct = 86%`, `pes_kg = 74`, `tube = False`, `r3 = 4`.
- **Dia 90 (avui):** `Q3 = 3`, `bulbar3 = 9`, `fvc_pct = 78%`, `pes_kg = 71` (`-4,1%`), `tube = False`, `r3 = 4`.

1. **Validació i càlcul de features (`visit_features`):** valida els rangs i calcula les **45 variables** de `FORM` fins al dia `90` (incloent pendents com `pend_bulbar` i `pes_canvi_pct`).
2. **Comprovació d'estat (`target_status`):** com que `tube == False`, `Q3 > 1` i `r3 > 3`, l'estat per a `joint_proc` és `ok`.
3. **Predicció mensual + propagació (`predict_states` → `propagate`):** l'XGBoost avalua 36 files (12 mesos × 3 estats `0, 1, 2`) i la cadena de Markov propaga la massa des de `[1, 0, 0, 0, 0]` fins al mes 12. D'aquí surten (xifres il·lustratives):
   - **A 6 mesos (`clinical["6"]`):** `nutrition_first = 0,24`, `respiration_first = 0,11`, `death_first = 0,02`, `event_free = 0,63` *(sumen `1,00`)*.
   - **Totes dues a 12 mesos (`states_both_12m`):** `0,14` *(sempre `≤ nutrition_first_12m + respiration_first_12m`)*.
   - **En qualsevol ordre (`any_order["12"]`):** probabilitat total de nutrició = `0,42` (`nutrition_first` + les que arriben després de VNI).
4. **Explicació (`POST /api/explain`):** calcula els **valors d'Owen exactes** per grups clínics (deglució, parla, capacitat vital, pes...).
5. **Si torna ja amb sonda (`tube = True`):** `target_status` retorna `already_observed` i l'app activa automàticament `single_form.joblib` per estimar el risc de VNI contra la mort.

### Part C: Exemple numèric pas a pas de la propagació (`predict_states` + `propagate`)
Suposem que per al **Mes 1** i **Mes 2** l'XGBoost retorna (després de posar a `0` la transició redundant als estats `1` i `2` i renormalitzar):
- `h[0]` (sense fites): `[0.80 es queda igual, 0.10 nutrició, 0.08 respiració, 0.02 mort]`
- `h[1]` (ja té nutrició): `[0.80 es queda igual, 0.00 nutrició, 0.15 respiració, 0.05 mort]`
- `h[2]` (ja té respiració): `[0.85 es queda igual, 0.10 nutrició, 0.00 respiració, 0.05 mort]`

Partim del **Mes 0** amb `mass = [1.00, 0.00, 0.00, 0.00, 0.00]`:
- **Mes 1:** només hi ha massa a l'estat `0`, així que `flows[0] = 1.00 * [0.80, 0.10, 0.08, 0.02]`.
  → `mass = [0.800, 0.100, 0.080, 0.000, 0.020]` *(suma `1.000`)*.
- **Mes 2:** multipliquem la nova massa de cada estat `0, 1, 2`:
  - `flows[0] = 0.80 * [0.80, 0.10, 0.08, 0.02] = [0.640, 0.080, 0.064, 0.016]`
  - `flows[1] = 0.10 * [0.80, 0.00, 0.15, 0.05] = [0.080, 0.000, 0.015, 0.005]`
  - `flows[2] = 0.08 * [0.85, 0.10, 0.00, 0.05] = [0.068, 0.008, 0.000, 0.004]`
  - Actualitzem `mass`:
    - `mass[0] = 0.640`
    - `mass[1] = 0.080 + 0.080 = 0.160`
    - `mass[2] = 0.064 + 0.068 = 0.132`
    - `mass[3] = 0 + 0.015 + 0.008 = 0.023` *(totes dues fites)*
    - `mass[4] = 0.020 + (0.016 + 0.005 + 0.004) = 0.045` *(mort)*
- **Resultats al Mes 2:**
  - `nutrition_first = 0.100 + 0.080 = 18,0%`, `respiration_first = 0.080 + 0.064 = 14,4%`, `death_first = 0.020 + 0.016 = 3,6%`, `event_free = 64,0%` *(sumen `100,0%`)*.
  - `both = 2,3%`.
  - `any_order`: nutrició `= 18,0% + 0,8% = 18,8%`, respiració `= 14,4% + 1,5% = 15,9%` *(i `18,8% + 15,9% = 18,0% + 14,4% + 2,3%`)*.
