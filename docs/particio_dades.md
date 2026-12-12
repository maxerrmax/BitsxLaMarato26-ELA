# Partició de dades (PRO-ACT)

## Resum del disseny
- **Unitat de partició:** pacient (`subject_id` únic). Totes les visites i taules d'un mateix pacient queden sempre dins del mateix conjunt (**0 solapament** entre `train`, `test` i entre `folds`, verificat amb `assert`).
- **Esquema:**
  - **`train` (80% — 7.800 pacients):** dividit en **5 folds estratificats** (`fold` `0..4`, 1.560 pacients/fold) per a validació creuada i selecció de models/hiperparàmetres.
  - **`test` (20% — 1.951 pacients):** conjunt *hold-out* intacte (`fold = -1`) reservat exclusivament per a l'avaluació final.
- **Llavor fixa:** `seed = 42` (script: [`src/01b_split_pacients.py`](../src/01b_split_pacients.py)).

## Revisió de camps (fuga i estratificació)
- **Camps d'agrupació (fuga):** revisades totes les 17 taules de PRO-ACT ([`results/eda/proact_estructura.txt`](../results/eda/proact_estructura.txt)), **no existeix** `study_id`, `site_id`, `center_id` ni `family_id`. L'únic identificador que agrupa registres és `subject_id`.
- **Camps d'estratificació:**
  1. **Esdeveniments competitius:** `gastro_proc_estat`, `vni_proc_estat` i `mort` (combinats en `prev`, `gv`, `g`, `v`, `m`, `c`).
  2. **`inici_bulbar`** (`1`, `0`, `na`).
  3. **`te_alsfrs_R`** (`1` = alguna visita ALSFRS-R, 63%; `0` = només ALSFRS antiga, 35%, que canvia com es detecta la VNI).

## Distribució verificada

| Partició | Pacients | Gastro ev. | Gastro prev. | VNI ev. | VNI prev. | Mort | Bulbar | ALSFRS-R |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **TOTAL** | 9.751 | 17.6% | 2.0% | 19.0% | 3.5% | 26.6% | 19.6% | 63.0% |
| **train** (80%) | 7.800 | 17.6% | 1.9% | 19.1% | 3.5% | 26.6% | 19.6% | 63.0% |
| **test** (20%) | 1.951 | 17.5% | 2.0% | 18.8% | 3.4% | 26.6% | 19.5% | 63.0% |
| **fold 0** | 1.560 | 17.4% | 2.2% | 18.8% | 3.5% | 26.8% | 19.7% | 62.9% |
| **fold 1** | 1.560 | 17.7% | 1.9% | 18.8% | 3.8% | 26.2% | 19.6% | 62.9% |
| **fold 2** | 1.560 | 17.6% | 1.9% | 19.2% | 3.7% | 26.0% | 19.6% | 63.0% |
| **fold 3** | 1.560 | 17.8% | 1.6% | 19.2% | 3.6% | 26.5% | 19.6% | 63.1% |
| **fold 4** | 1.560 | 17.6% | 2.2% | 19.4% | 3.1% | 27.5% | 19.7% | 62.9% |

## Estructura dels fitxers generats (`data_proc/`, no versionats a git)

```text
data_proc/
├── splits_pacients.csv          # subject_id, split (train/test), fold (0..4 o -1)
├── esdeveniments_pacient.csv    # cohort completa (9.751 pacients)
├── visites_alsfrs.csv           # visites ALSFRS netejades
├── train/                       # 7.800 pacients (80%)
│   ├── esdeveniments_pacient.csv  (inclou columna `fold` 0..4)
│   ├── visites_alsfrs.csv         (inclou columna `fold` 0..4)
│   └── F_PROACT_*.csv             (totes les taules PRO-ACT filtrades a train)
└── test/                        # 1.951 pacients (20%, hold-out)
    ├── esdeveniments_pacient.csv
    ├── visites_alsfrs.csv
    └── F_PROACT_*.csv             (totes les taules PRO-ACT filtrades a test)
```

## Per què 5-fold CV dins de `train` (i no folds al `test` ni LOOCV)
- **Folds dins de `train`, `test` intacte:** la validació creuada serveix per comparar arquitectures, ajustar hiperparàmetres i revisar calibració sense tocar el conjunt `test`. Fer folds dins del `test` contaminaria l'avaluació final.
- **Per què no Leave-One-Out (LOOCV):** amb 7.800 pacients a `train`, LOOCV obligaria a entrenar 7.800 models; a més, les mètriques de riscos competitius (AUC dependent del temps, incidència acumulada d'Aalen–Johansen i calibració) requereixen grups de pacients i no es poden estimar sobre un sol pacient.

## Com reproduir la partició

```bash
python src/01_etiquetes.py "data/2026_07_28_PROACT_ALL_FORMS"
python src/01b_split_pacients.py "data/2026_07_28_PROACT_ALL_FORMS"
```

> **Confidencialitat:** `data/` i `data_proc/` estan inclosos al `.gitignore`. No pugeu mai dades individuals de pacients a GitHub ni les compartiu fora de l'equip.
