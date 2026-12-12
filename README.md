# Repte 1 · Gastrostomia en l'ELA — estat del projecte

[Guia de l’equip (PDF)](docs/Guia_equip_ELA.pdf) · [Inferència](docs/inferencia.md) · [Auditoria](docs/auditoria_entrega.md) · [Interpretabilitat](docs/interpretabilitat.md) · [Assaig acústic](results/audio_stress/README.md)

## Per a la presentació

- **Xifres oficials, amb el fitxer que genera cadascuna:** [`results/xifres_presentacio.md`](results/xifres_presentacio.md).
- **App web (demo):** `uvicorn webapp.server:app --reload` i obre http://127.0.0.1:8000 ([detalls](webapp/README.md)).
- **Tests:** `python -m unittest discover -s tests` (19 tests) i `python -m experiments.check_app` (Streamlit).

## Tauler integrat de recerca

Amb els models privats preparats, executeu `python -m streamlit run src/app.py --server.address localhost` des de l'arrel. Feu la demostració amb entrades sintètiques. No pengeu enregistraments de pacients en servidors externs.

El model per defecte és XGBoost clínic amb 53 variables. La probabilitat de tots dos esdeveniments prové del multiestat i es mostra a part. Els [resultats del pilot](results/experiments/exp6/summary.tsv) corresponen als cinc folds d'entrenament amb seguiment comú, intervals solapats censurats i marge exploratori de 60 dies per a la mort. Les [mètriques de test històriques](results/sense_assaig/resum.txt) pertanyen als comparadors de 58 variables. No s'han de combinar.

La pestanya de veu fa cribratge transversal de Q3 ≤ 2 amb V5. El [model DSP54 per a Q3 ≤ 3](results/audit_veu/dsp.txt) queda com a anàlisi separada. No hi ha vinculació entre participants de VOC-ALS i PRO-ACT ni validació externa.

Per regenerar els paquets locals, prepareu primer la partició i la memòria cau SciPy [segons el protocol](docs/auditoria_1_5.md). Amb `data_proc/train`, `data_proc/vocals_wav_features.csv` i els WAV descomprimits a `data/`, executeu els passos següents. El reajust dels comparadors només cal si no existeixen i es vol reproduir la prova completa.

```bash
python -m pip install -r requirements.txt
python -m experiments.export_app
python -m experiments.voice_local
python -m src.train_final --app-only
python -m experiments.check_app
```

## Scripts històrics

| Script | Què fa | Surt |
|---|---|---|
| `00_eda.py "data\2026_07_28_PROACT_ALL_FORMS"` | Exploració de PRO-ACT: buits, duplicats, distribucions, valors impossibles, disponibilitat de variables | `eda_resum.txt`, `eda_buits.csv`, `eda_*.png` |
| `00_eda_vocals.py "data\VOC-ALS.xlsx"` | Exploració de VOC-ALS i correlació veu ↔ deglució/parla | `eda_vocals_*.txt/.csv/.png` |
| `01_etiquetes.py "data\2026_07_28_PROACT_ALL_FORMS"` | Neteja i construcció de les etiquetes (gastrostomia, VNI, mort, i necessitat: deglució ≤2, FVC <50%, pes −5%) | `resum_etiquetes.txt`, `fig_km_vs_aj.png`, `fig_necessitat_vs_procediment.png`, `data_proc/` |
| `02_model.py "data\2026_07_28_PROACT_ALL_FORMS"` | Model dinàmic de riscos competitius (gastrostomia vs VNI vs mort), validació per pacient, comparació amb Lizio 2026 | `metriques_model.*`, `fig_calibracio.png`, `fig_auc.png`, `fig_coeficients.png`, `model_final.joblib` |

Requisits: `pip install pandas openpyxl scipy matplotlib lifelines scikit-learn joblib`

**No compartir fora de l'equip** la carpeta `data_proc/` ni les dades originals (són dades per pacient).

## Dades (PRO-ACT)

- 9.751 pacients amb ALSFRS; mediana de 8 visites (≈1 al mes); seguiment mediana ≈10 mesos.
- 63% de les visites són ALSFRS-R; 35% ALSFRS antiga (sense ortopnea ni R3). Les fem servir totes, amb la dispnea harmonitzada.
- **FVC% només al 42% dels pacients** (els litres hi són gairebé sempre, però falta el predit i l'alçada) → al model fem servir litres i canvi respecte a la primera mesura.
- Pes al 87%; edat 90%; data d'inici 96%; lloc d'inici 64%; estat vital (DEATHDATA) només 40%.
- **No hi ha identificador d'assaig** → validació per pacient (no per assaig).
- No hi ha dates de gastrostomia ni VNI: es dedueixen de l'ALSFRS-R (gastrostomia: Q5b o Q3 ≤ 1; VNI: R3 ≤ 3 o Q10 ≤ 1), amb la data entre dues visites. Les gastrostomies dels esdeveniments adversos (~580 registres) donen data exacta.

## Decisions de neteja

- Textos a columnes numèriques → buit; ítems fora de 0–4 → buit; edat <18 o >100 → buit; sexe unificat.
- FVC en mL → L; FVC% <5 o >200 → buit; pes en lliures → kg; pes <25 o >250 kg → buit.
- Duplicats pacient+dia: ítems ALSFRS → el valor més baix; pes → mediana; FVC → màxim.
- Lloc d'inici: "Bulbar" vs "Limb/Spinal/Spine/Other" (text o columnes 0/1).

## Resultats fins ara

- Esdeveniments: 1.714 gastrostomies, 1.855 VNI; ~1.600–1.700 morts abans de cada esdeveniment.
- **Kaplan–Meier (mort = censura) sobreestima** el risc ~5 punts a 24 mesos respecte a Aalen–Johansen (gastrostomia 34% vs 29%; VNI 35% vs 30%).
- **Necessitat ≫ procediment**: a 12 mesos, deglució ≤2 ≈33% i pes −5% ≈52% vs gastrostomia registrada ≈19%; FVC <50% ≈32% vs VNI ≈21%.
- Per procediment, la VNI arriba primer més sovint (1.379 vs 1.107 pacients).
- VOC-ALS: 102 ELA + 51 controls. La variabilitat de F0 (vocals E/O/U, síl·laba TA) es correlaciona amb la deglució (ρ ≈ −0,3); 16 de 55 característiques amb p<0,05 (≈3 esperades per atzar).

## Limitacions conegudes (per a la presentació)

- PRO-ACT són pacients d'assaig: més joves, menys bulbars, seguiment curt.
- Si un pacient surt de l'assaig sense l'esdeveniment i se'n coneix la mort més tard, el comptem com a "mort abans" (no sabem si hi va haver gastrostomia entremig).
- L'etiqueta de procediment reflecteix decisions (i rebuigs) a més de necessitat.
