# Mòdul de Veu (VOC-ALS · 1.224 àudios `.wav`) i Pont de Telemonitoratge amb PRO-ACT

## 1. Objectiu i Encaix al Repte 1
VOC-ALS (`data/VOC-ALS_Synapse/`: 153 participants — **102 amb ELA** i 51 controls sans; **1.224 fitxers `.wav`**) és una cohort transversal independent de PRO-ACT (no comparteixen `subject_id`). Per això l'integrem com un **Mòdul de Cribratge i Telemonitoratge Remot per Veu**:
1. Extreu biomarcadors acústics clínicament interpretables directament dels **1.224 àudios `.wav`** (5 vocals sostingudes `A/E/I/O/U` + 3 tasques rítmiques diadococinètiques `PA/TA/KA`).
2. Prediu **disfàgia (`Q3 <= 2` i `Q3 <= 3`)**, **afectació bulbar (`Q1 <= 3`, `bulbar3`)** i **reserva respiratòria (`FVC%`, `FVC% < 70%`)** només a partir de la veu.
3. **Pont *Veu → PRO-ACT*:** quantifica quanta capacitat predictiva de gastrostomia i VNI recuperen els nostres models longitudinals de PRO-ACT quan actualitzem l'estat bulbar remotament per veu entre visites presencials.

---

## 2. Extracció DSP dels `.wav` ([`src/voice_features.py`](../src/voice_features.py))
Més enllà de les 55 features Praat bàsiques de `VOC-ALS.xlsx`, hem extret **60 biomarcadors acústics nous** (0 `NaN`, 0 `inf`, 100% offline i deterministes):
- **Temps Màxim de Fonació (MPT) i suport respiratori:** durada activa de veu (`mpt_voiced_s`), ràtio de silenci i pendent de decaïment d'energia RMS (`rms_decay_slope`, fatiga vocal).
- **Diadococinèsia (DDK `PA/TA/KA`):** taxa de síl·labes/segon (`ddk_rate`), irregularitat rítmica (`ddk_isi_cv`) i durada activa DDK (`ddk_mpt_mean`).
- **Estabilitat fonatòria i espectral:** trajectòria `F0` (`mean`, `std`, `iqr`, `voiced_frac`), proxy de bufec (`h1_h2_proxy`), `spectral_centroid/flatness/rolloff`, `zcr` i els 8 primers `MFCC` (mitjana i DE).

### Correlacions fisiològiques directes (ELA, $n=102$)
- **`ddk_mpt_mean` vs `FVC%`:** **Spearman $\rho = 0.567$ ($p = 5.12 \times 10^{-10}$)** — la durada de fonació rítmica reflecteix directament la capacitat vital pulmonar!
- **`ddk_rate_min` vs `Q3_Swallowing`:** **Spearman $\rho = 0.302$ ($p = 0.0021$)**.

![Correlacions clíniques MPT vs FVC% i DDK vs Deglució](../results/voice/plots/fig_voice_clinical_scatter.png)

---

## 3. Ablació en Repeated Stratified 5×5-fold CV i Test de Permutació ([`exp4_voice_benchmark_cv.py`](../experiments/exp4_voice_benchmark_cv.py))
Com que $n=102$ és una mostra petita, avaluem tots els models amb **Repeated Stratified 5×5-fold CV** (25 particions per participant `ID`, zero fuga de variables clíniques verificada amb `assert`) i **100 permutacions d'etiquetes** ($p$-valor empíric contra l'atzar):

| Tasca clínica ($n=102$ ELA; `als_vs_hc` $n=153$) | Mètrica | Excel Praat (55) | **Noves `.wav` DSP (60)** | Combinat (115) | Combinat + Edat/Sexe | **Test Permutació ($p$)** |
|---|---|---:|---:|---:|---:|---:|
| **`swallowing_early` (`Q3 <= 3`, 45 pos.)** | ROC-AUC | 0.678 | **0.825** *(+0.147!)* | 0.811 | 0.811 | **`p = 0.0099`** *(null 0.493)* |
| **`swallowing_need` (`Q3 <= 2`, 18 pos.)** | ROC-AUC | 0.670 | **0.816** *(+0.146!)* | 0.801 | 0.803 | **`p = 0.0099`** *(null 0.499)* |
| **`speech_impairment` (`Q1 <= 3`, 49 pos.)** | ROC-AUC | 0.721 | 0.786 | **0.790** *(+0.069)* | 0.785 | **`p = 0.0099`** *(null 0.491)* |
| **`fvc_low70` (`FVC% < 70%`)** | ROC-AUC | 0.702 | **0.792** *(+0.090!)* | 0.786 | 0.786 | **`p = 0.0099`** *(null 0.506)* |
| **`bulbar3_reg` (`0–12`)** | Spearman $\rho$ | 0.378 | 0.643 | **0.646** *(+0.268!)* | **0.646** | **`p = 0.0099`** *(null -0.008)* |
| **`fvc_reg` (`FVC%`)** | Spearman $\rho$ | 0.356 | 0.531 | **0.541** *(+0.185!)* | **0.541** | **`p = 0.0099`** *(null -0.010)* |
| `als_vs_hc` (control qualitat, $n=153$) | ROC-AUC | 0.684 | **0.729** | 0.718 | 0.726 | — |

![Ablació Excel Praat vs .wav DSP vs Combinat](../results/voice/plots/fig_voice_ablation.png)

### Per què els `.wav` DSP milloren tant respecte a `VOC-ALS.xlsx`?
1. `VOC-ALS.xlsx` només contenia 5 mesures puntuals (`F0`, `HNR`, `Jitter`, `Shimmer`) i **no mesurava ni durada de fonació (MPT) ni ritme DDK ni espectre MFCC**.
2. Els models petits regularitzats (`LogisticRegression L2/L1`, `ElasticNet`, `RandomForest depth=2–4`) aprofiten les 60 features `.wav` sense sobreajustar: totes 6 tasques clíniques passen el test de permutació a **$p = 0.0099$** (cap permutació aleatòria d'entre 100 s'apropa a la puntuació real).
3. Afegir `Age` i `Sex` (`combined_demo`) pràcticament no canvia les mètriques, confirmant que la senyal prové realment de la **veu** i no de confusors demogràfics.

Heatmaps de robustesa i top biomarcadors:
- ![Heatmap disfàgia primerenca](../results/voice/plots/heatmap_voice_swallowing_early.png)
- ![Heatmap afectació parla](../results/voice/plots/heatmap_voice_speech.png)
- ![Top biomarcadors acústics](../results/voice/plots/fig_voice_top_biomarkers.png)

---

## 4. Pont *Veu (VOC-ALS) → PRO-ACT*: Telemonitoratge entre Visites ([`src/train_voice.py`](../src/train_voice.py))
Vam mesurar l'error empíric fora de mostra (OOF) dels models de veu sobre `Q1`, `Q3`, `bulbar3` i `FVC%` i vam simular un escenari de **telemonitoratge remot** sobre el conjunt `test` (20% hold-out) de PRO-ACT:

| Model PRO-ACT (`test`, 6 mesos) | Visita presencial completa | **Telemonitoratge per Veu** | Sense avaluació bulbar (`NaN`) | **Recuperació predictiva per Veu** |
|---|---:|---:|---:|---:|
| **Gastrostomia (`HistGBM Mono`)** | AUC **0.899** · ECE 0.0159 | AUC **0.886** · ECE **0.0165** ($\rho=0.93$) | AUC 0.811 · ECE 0.0849 | **85.2% recuperat** *(i 5× millor ECE!)* |
| **Gastrostomia (`XGBoost`)** | AUC **0.900** · ECE 0.0162 | AUC **0.889** · ECE **0.0178** ($\rho=0.94$) | AUC 0.812 · ECE 0.0817 | **87.6% recuperat** |
| **Conjunt Nutrició (`XGBoost`)** | AUC **0.910** · ECE 0.0155 | AUC **0.899** · ECE **0.0138** ($\rho=0.94$) | AUC 0.832 · ECE 0.0744 | **85.9% recuperat** |
| **Conjunt VNI / Resp. (`XGBoost`)** | AUC **0.856** · ECE 0.0127 | AUC **0.851** · ECE **0.0137** ($\rho=0.99$) | AUC 0.855 · ECE 0.0263 | **2× millor calibració** *(VNI depèn de VC)* |

![Pont Veu a PRO-ACT](../results/voice/plots/fig_voice_proact_bridge.png)

## 5. Limitacions Honestes (per al Jurat)
- **Mostra transversal petita ($n=102$ ELA, 18 amb `Q3 <= 2`):** les barres d'error entre folds són àmplies (`DE ~0.07–0.15`), tot i la significació sòlida ($p = 0.0099$).
- **Cohorts no enllaçables:** el pont *Veu → PRO-ACT* és una simulació rigorosa basada en l'error empíric OOF de VOC-ALS, no una validació longitudinal directe sobre pacients amb gravacions repetides (per això caldria una cohort longitudinal de veu com SAND/Answer ALS).
