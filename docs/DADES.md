# Estructura de les dades

> Aquest document descriu **l'estructura** de les dades, no les dades. Les dades reals són a `data/`,
> fora del git. Escriviu el codi a partir d'aquest document: **no cal obrir `data/` ni `data_proc/`**.
> Si cal provar el codi, genereu dades sintètiques amb aquestes columnes.
>
> Com es reparteixen els pacients entre entrenament i test: [`particio_dades.md`](particio_dades.md).

Font: `results/eda/proact_estructura.txt`, `results/eda/vocals_estructura.txt`, `results/eda/vocals_llegenda.txt`
i el `README.md`. Els % de buits marcats amb * s'han calculat només sobre les primeres 200 files i són orientatius.

Marcadors: `[OMPLIR]` = cal que algú amb accés a les dades hi posi els valors de les categories (no hi poseu valors de pacients).

---

## 1. PRO-ACT — `data/2026_07_28_PROACT_ALL_FORMS/*.csv`

Format comú:
- **Format llarg**: diverses files per pacient (una per visita, mesura o esdeveniment). Clau: `subject_id` (int).
- **Temps**: les columnes `*_Delta` són **dies relatius a l'inici de l'assaig** (dia 0 ≈ inici de l'assaig). Valors negatius = abans de l'inici (p. ex. l'inici dels símptomes). No hi ha dates de calendari.
- **No hi ha identificador d'assaig.** La validació es fa per pacient.
- ~9.751 pacients amb ALSFRS; mediana de 8 visites (≈1/mes); seguiment mediana ≈10 mesos.
- Separador `,`, capçalera a la primera fila.

### F_PROACT_ALSFRS.csv (85.096 files) — clau del repte
| columna | tipus | significat |
|---|---|---|
| subject_id | int | pacient |
| ALSFRS_Delta | float | dia de la visita |
| Q1_Speech, Q2_Salivation, Q3_Swallowing | float 0–4 | ítems bulbars |
| Q4_Handwriting | float 0–4 | motor fi |
| Q5a_Cutting_without_Gastrostomy | float 0–4 | motor fi, sense gastrostomia |
| Q5b_Cutting_with_Gastrostomy | float 0–4 | **només si té gastrostomia** (~85% buit*) |
| Q6_Dressing_and_Hygiene | float 0–4 | motor fi |
| Q7_Turning_in_Bed, Q8_Walking, Q9_Climbing_Stairs | float 0–4 | motor groller |
| Q10_Respiratory | float 0–4 | ítem respiratori de l'**ALSFRS antiga** (10 ítems); ~68% buit* |
| R_1_Dyspnea, R_2_Orthopnea, R_3_Respiratory_Insufficiency | float 0–4 | ítems respiratoris de l'**ALSFRS-R** |
| ALSFRS_Total | float 0–40 | total de l'escala antiga |
| ALSFRS_R_Total | float 0–48 | total ALSFRS-R |
| Mode_of_Administration | text (2 cat.) | `[OMPLIR]`; ~90% buit* |
| ALSFRS_Responded_By | — | sempre buit |

Notes:
- 63% de visites són ALSFRS-R i 35% ALSFRS antiga (sense R_2 ni R_3).
- **Fuita d'informació**: segons el protocol, Q3 ≤ 1 i Q5b indiquen gastrostomia i R_3 ≤ 3 indica VNI. No es poden fer servir com a predictors de l'esdeveniment que codifiquen.
- Hi ha duplicats pacient+dia. Regla actual: ítems → el valor més baix.

### F_PROACT_FVC.csv (50.259 files)
| columna | tipus | significat |
|---|---|---|
| subject_id | int | |
| Forced_Vital_Capacity_Delta | float | dia |
| Subject_Liters_Trial_1/2/3 | float | FVC en litres (o mL, vegeu Units), 3 intents |
| pct_of_Normal_Trial_1/2/3 | float | FVC % del predit (~71% buit* al trial 1) |
| subject_normal | float | valor predit |
| Forced_Vital_Capacity_Units | text (2 cat.) | `[OMPLIR]` (L / mL) |

Nota: el FVC% només està disponible per al 42% dels pacients. Els litres hi són gairebé sempre. Regla actual: mL → L; FVC% < 5 o > 200 → buit; duplicats → màxim.

### F_PROACT_SVC.csv (34.411 files)
Igual que FVC però amb la capacitat vital lenta: `Subject_Liters_Trial_1`, `Subject_Liters__Trial_2_`, `Subject_Liters__Trial_3_`, `pct_of_Normal_Trial_1/2/3`, `Subject_Normal`, `Slow_vital_Capacity_Delta`, `Slow_Vital_Capacity_Units` (3 cat.).

### F_PROACT_VITALSIGNS.csv (91.056 files)
`subject_id`, `Vital_Signs_Delta`, `Weight` + `Weight_Units`, `Height` + `Height_Units` (~91% buit*), `Pulse`, `Blood_Pressure_Systolic/Diastolic` (+ `_Units`), `Respiratory_Rate`, `Temperature` (+ `_Units`).
Hi ha moltes columnes `Baseline_*`, `Endpoint_*`, `Supine_*` i `Standing_*` que són buides o gairebé buides.
Regla actual per al pes: lliures → kg; < 25 o > 250 kg → buit; duplicats → mediana.

### F_PROACT_DEMOGRAPHICS.csv (13.717 files, ~1 per pacient)
`subject_id`, `Demographics_Delta`, `Age` (float, anys), `Date_of_Birth` (~86% buit*), `Sex` (text, 4 variants `[OMPLIR]` → s'unifiquen a M/F), `Ethnicity` (4 cat.), `Race_*` (indicadors 0/1, majoritàriament buits).

### F_PROACT_ALSHISTORY.csv (14.898 files)
| columna | tipus | significat |
|---|---|---|
| subject_id | int | |
| Site_of_Onset | text (5 cat.) | `[OMPLIR]`; ~56% buit* |
| Site_of_Onset___Bulbar / ___Limb / ___Limb_and_Bulbar / ___Spine / ___Other | float 0/1 | lloc d'inici en format d'indicadors (alternatiu a la columna de text) |
| Onset_Delta | float | dia d'inici dels símptomes (negatiu) |
| Diagnosis_Delta | float | dia del diagnòstic (negatiu) |
| Symptom, Location | text | símptoma i localització inicials |
| Subject_ALS_History_Delta | float | dia del registre |

Regla actual: inici "Bulbar" vs la resta ("Limb/Spinal/Spine/Other"), combinant el text i els indicadors. Lloc d'inici disponible al 64%; data d'inici al 96%.

### F_PROACT_DEATHDATA.csv (5.509 files)
`subject_id`, `Subject_Died` (text, 2 cat. `[OMPLIR]`, p. ex. Yes/No), `Death_Days` (float, dia de la mort).
Estat vital només per al ~40% dels pacients.

### F_PROACT_ADVERSEEVENTS.csv (85.191 files)
`subject_id`, `Lowest_Level_Term`, `Preferred_Term`, `High_Level_Term`, `High_Level_Group_Term`, `System_Organ_Class`, `SOC_Abbreviation`, `SOC_Code` (termes MedDRA), `Severity` (6 cat.), `Outcome` (9 cat.), `Start_Date_Delta`, `End_Date_Delta`.
Rellevant: termes com "Gastrostomy", "Gastrostomy tube insertion", "Respiratory failure" o "Tracheostomy" donen **la data exacta** d'alguns procediments (~580 registres de gastrostomia). Vegeu `results/eda/termes_ae.txt`.

### Altres taules (menys rellevants)
| fitxer | columnes |
|---|---|
| F_PROACT_RILUZOLE.csv | subject_id, Subject_used_Riluzole (2 cat.), Riluzole_use_Delta |
| F_PROACT_TREATMENT.csv | subject_id, Study_Arm (2 cat.), Treatment_Group_Delta |
| F_PROACT_ELESCORIAL.csv | subject_id, el_escorial (4 cat.), delta_days |
| F_PROACT_FAMILYHISTORY.csv | subject_id, Family_History_Delta, Neurological_Disease, un indicador per parent (Mother, Father, Sister…), gairebé tot buit |
| F_PROACT_CONMEDS.csv | subject_id, Medication_Coded, Start_Delta, Stop_Delta, Dose, Unit, Frequency, Route |
| F_PROACT_LABS.csv (149 MB, 3,2 M files) | subject_id, Test_Name, Test_Result, Test_Unit, Laboratory_Delta (format llarg: una fila per prova) |
| F_PROACT_MUSCLESTRENGTH.csv | subject_id, Test_Name, Test_Category, Test_Location, Test_Laterality, MS_Delta, Test_trial, Test_Result, Test_Unit, Test_Break |
| F_PROACT_HANDGRIPSTRENGTH.csv | igual que l'anterior + Test_Setting, DominantHand |
| F_PROACT_NEUROFILAMENT.csv | subject_id, Collection_Delta, Matrix (2 cat.), Analyte, Result, Unit |

### Sortides derivades (`data_proc/`, generades per `src/01_etiquetes.py` i `src/02_model.py`, NO compartir)
- `esdeveniments_pacient.csv`: una fila per pacient amb els temps i els tipus d'esdeveniment (gastrostomia, VNI, mort, censura).
- `visites_alsfrs.csv`: visites netejades.
- `landmarks.csv`, `prediccions_oof.csv`.
Per conèixer-ne les columnes exactes, consulteu el codi de `src/01_etiquetes.py` i `src/02_model.py`.

---

## 2. VOC-ALS — `data/VOC-ALS.xlsx`

Fulls: `VOC-ALS_Data`, `Legend`, `Cantagallo_Questionnaire`.
**Atenció**: a `VOC-ALS_Data` la **capçalera real és a la fila 1** (la fila 0 és `Column-1, Column-2, …`). Llegiu-lo amb `header=None` i busqueu la fila de capçalera (vegeu `src/00_eda_vocals.py`).
153 participants (102 ELA + 51 controls), **una fila per participant** (transversal, sense seguiment), 89 columnes.

| bloc | columnes |
|---|---|
| identificació | `ID` |
| demografia | `Age (years)`, `Sex` (F/M) |
| grup | `Category` (ALS / HC = control sa) |
| clínica | `OnsetRegion`, `Therapy`, `GeneticTest` (C9orf72, SOD1, FUS, TARDBP…), `DiagnosticDelay` (inici dels símptomes → diagnòstic), `DiseaseDuration` (inici → prova), `FVC%`, `ALSFRS-R_TotalScore` (0–48), `ProgressionRate` = (48 − ALSFRS-R)/durada, `Revised_ElEscorial_Criteria`, `KingClinicalStage` (1–4A/4B) |
| ítems ALSFRS-R (0–4) | `ALSFRS-R_SpeechSubscore`, `_SalivationSubscore`, `_SwallowingSubscore`, `_HandwritingSubscore`, `_CuttingFoodSubscore`, `_CuttingFoodWithGastrostomySubscore`, `_DressingHygieneSubscore`, `_TurningBedSubscore`, `_WalkingSubscore`, `_ClimbingStairsSubscore`, `_DyspneaSubscore`, `_OrthopneaSubscore`, `_BreathingInsufficiencySubscore` |
| força (MRC) | `MRC_HeadMuscles` (0–15), `MRC_UpperLimbMuscles` (0–70), `MRC_LowerLimbsMuscles` (0–60) |
| motoneurona superior (PUMNS) | `PUMNS_BulbarSubscore` (0–4), `PUMNS_UpperLimbsSubscore` (0–14), `PUMNS_LowerLimbsSubscore` (0–14) |
| veu (55 columnes) | `{meanF0Hz, stdevF0Hz, HNR, localJitter, localShimmer}_{tasca}`, amb tasca ∈ `A, E, I, O, U` (vocals sostingudes), `PA, TA, KA` (diadococinèsia), `monologue`, `reading`, `weekdays` |
| autopercepció | `Cantagallo_Questionnaire` (0–140; 0–6 absent, 7–34 lleu, 35–69 moderat, 70–133 greu, 134–140 total) |

Els valors de `OnsetRegion`, `Therapy` i `Revised_ElEscorial_Criteria` són `[OMPLIR]`. Les definicions completes són al full `Legend` (`results/eda/vocals_llegenda.txt`).
