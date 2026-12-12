# Mòdul de Veu (VOC-ALS · 1.224 àudios `.wav`) i Pont de Telemonitoratge amb PRO-ACT

> **Actualització per a la demo.** La interfície [d'inferència](inferencia.md) utilitza un classificador nou de Q3 ≤ 2 amb 59 variables exclusivament acústiques. En 102 participants amb ELA (18 positius), l'AUC és 0,808, AP 0,618 i Brier 0,115. Validació creuada niada amb cinc folds externs i tres folds interns per triar regularització. En 100 permutacions repetint la selecció, cap AUC nul·la arriba al valor real (p = 1/101). És una validació interna transversal. Els resultats històrics següents corresponen a altres configuracions.

## 1. Objectiu i Encaix al Repte 1
VOC-ALS (`data/VOC-ALS_Synapse/`: 153 participants — **102 amb ELA** i 51 controls sans; **1.224 fitxers `.wav`**) és una cohort transversal independent de PRO-ACT (no comparteixen `subject_id`). Per això l'integrem com un **Mòdul de Cribratge i Telemonitoratge Remot per Veu**:
1. Extreu biomarcadors acústics clínicament interpretables directament dels **1.224 àudios `.wav`** (5 vocals sostingudes `A/E/I/O/U` + 3 tasques rítmiques diadococinètiques `PA/TA/KA`).
2. El benchmark estudia la relació entre característiques acústiques, demografia i indicadors funcionals mesurats a la mateixa visita.
3. El pont amb PRO-ACT és una simulació de sensibilitat, desactivada a la demo.

---

## 2. Extracció DSP dels `.wav` ([`src/voice_features.py`](../src/voice_features.py))
El bloc històric WAV inclou 59 variables d'àudio i `mpt_to_age_ratio`, que també utilitza l'edat. Les 55 variables Praat provenen del full de càlcul.
- **Temps Màxim de Fonació (MPT) i suport respiratori:** durada activa de veu (`mpt_voiced_s`), ràtio de silenci i pendent de decaïment d'energia RMS (`rms_decay_slope`, fatiga vocal).
- **Diadococinèsia (DDK `PA/TA/KA`):** taxa de síl·labes/segon (`ddk_rate`), irregularitat rítmica (`ddk_isi_cv`) i durada activa DDK (`ddk_mpt_mean`).
- **Estabilitat fonatòria i espectral:** trajectòria `F0` (`mean`, `std`, `iqr`, `voiced_frac`), proxy de bufec (`h1_h2_proxy`), `spectral_centroid/flatness/rolloff`, `zcr` i els 8 primers `MFCC` (mitjana i DE).

### Correlacions fisiològiques directes (ELA, $n=102$)
- **`ddk_mpt_mean` vs `FVC%`:** **Spearman $\rho = 0.567$ ($p = 5.12 \times 10^{-10}$)**. Associació transversal, sense equivalència amb una espirometria.
- **`ddk_rate_min` vs `Q3_Swallowing`:** **Spearman $\rho = 0.302$ ($p = 0.0021$)**.

![Correlacions clíniques MPT vs FVC% i DDK vs Deglució](../results/voice/plots/fig_voice_clinical_scatter.png)

---

## 3. Ablació en Repeated Stratified 5×5-fold CV i Test de Permutació ([`exp4_voice_benchmark_cv.py`](../experiments/exp4_voice_benchmark_cv.py))
El benchmark original utilitza cinc repeticions de cinc folds i compara configuracions amb les mateixes particions que usa per seleccionar-les. Les 100 permutacions mantenen la configuració guanyadora. Els valors p no incorporen la cerca completa ni descarten fuites. El bloc WAV de la taula inclou una ràtio amb edat.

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
2. La selecció sobre les mateixes particions pot produir optimisme. Els resultats són exploratoris.
3. L'ablació demogràfica no descarta confusió per edat perquè ja hi ha una ràtio amb edat.

Heatmaps de robustesa i top biomarcadors:
- ![Heatmap disfàgia primerenca](../results/voice/plots/heatmap_voice_swallowing_early.png)
- ![Heatmap afectació parla](../results/voice/plots/heatmap_voice_speech.png)
- ![Top biomarcadors acústics](../results/voice/plots/fig_voice_top_biomarkers.png)

---

## 4. Pont *Veu (VOC-ALS) → PRO-ACT*: Telemonitoratge entre Visites ([`src/train_voice.py`](../src/train_voice.py))
La simulació històrica afegeix soroll gaussià als valors PRO-ACT reals de Q1, Q3 i suma bulbar. Conserva Q2 i derivats de la visita, incloses pendents. El percentatge mesura la fracció de la diferència d'AUC entre dades completes i tres camps buits que es recupera amb valors pertorbats. No equival al rendiment de gravacions domiciliàries. El pont no s'ha reexecutat sobre test.

| Model PRO-ACT (`test`, 6 mesos) | Visita presencial completa | **Telemonitoratge per Veu** | Sense avaluació bulbar (`NaN`) | **Recuperació predictiva per Veu** |
|---|---:|---:|---:|---:|
| **Gastrostomia (`HistGBM Mono`)** | AUC **0.899** · ECE 0.0159 | AUC **0.886** · ECE **0.0165** ($\rho=0.93$) | AUC 0.811 · ECE 0.0849 | **84.9% recuperat** *(i 5× millor ECE!)* |
| **Gastrostomia (`XGBoost`)** | AUC **0.900** · ECE 0.0162 | AUC **0.889** · ECE **0.0178** ($\rho=0.94$) | AUC 0.812 · ECE 0.0817 | **87.6% recuperat** |
| **Conjunt Nutrició (`XGBoost`)** | AUC **0.910** · ECE 0.0155 | AUC **0.899** · ECE **0.0138** ($\rho=0.94$) | AUC 0.832 · ECE 0.0744 | **85.9% recuperat** |
| **Conjunt VNI / Resp. (`XGBoost`)** | AUC **0.856** · ECE 0.0127 | AUC **0.851** · ECE **0.0137** ($\rho=0.99$) | AUC 0.855 · ECE 0.0263 | **2× millor calibració** *(VNI depèn de VC)* |

![Pont Veu a PRO-ACT](../results/voice/plots/fig_voice_proact_bridge.png)

## 5. Limitacions Honestes (per al Jurat)
- Només hi ha 18 positius per a Q3 ≤ 2. Els resultats són sensibles a la partició.
- Les cohorts no estan enllaçades. La simulació no valida el seguiment longitudinal amb gravacions.
