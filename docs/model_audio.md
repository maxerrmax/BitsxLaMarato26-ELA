# Model d'Àudio (Veu · VOC-ALS)

Documentació tècnica del mòdul de cribratge i telemonitoratge remot per veu d'**Alè**, implementat a [`src/voice_features.py`](../src/voice_features.py), [`src/audio_quality.py`](../src/audio_quality.py), [`experiments/audio_compare.py`](../experiments/audio_compare.py) i [`experiments/voice_local.py`](../experiments/voice_local.py).

> **Àmbit d'ús:** Cohort transversal independent (**VOC-ALS**). Dona una puntuació de cribratge de `0` a `1` (`current_q3_le_2_score`) que estima la probabilitat actual de disfàgia (`Q3_Swallowing ≤ 2`). **No** és un diagnòstic ni un risc futur calibrat, i no s'injecta com a `Q3` dins del model longitudinal de PRO-ACT.

---

## 1. Dades i etiquetatge

### Cohort VOC-ALS
- **Fitxers originals:** `data/VOC-ALS.xlsx` (full `VOC-ALS_Data`) i **1.224 gravacions `.wav`**.
- **Participants:** 153 persones (**102 amb ELA** i **51 controls sans `HC`**), una fila per participant (estudi transversal, sense seguiment longitudinal).
- **8 tasques gravades per persona:**
  - **5 vocals sostingudes:** `phonationA`, `phonationE`, `phonationI`, `phonationO`, `phonationU`.
  - **3 tasques rítmiques diadococinètiques (DDK):** `rhythmPA`, `rhythmTA`, `rhythmKA`.

### Com fem l'etiquetatge
Per al model desplegat a l'aplicació (`voice.joblib` i `voice_aug.joblib`):
1. **Selecció de cohort:** ens quedem únicament amb els **102 participants amb ELA** (`Category == "ALS"`) que tenen `Q3_Swallowing` informat.
2. **Etiqueta binària (`Q3_Swallowing ≤ 2`):**
   - `y = 1` (**18 casos positius**): pacients amb afectació moderada-greu de la deglució (necessiten canvis de consistència o suport).
   - `y = 0` (**84 casos negatius**): pacients amb `Q3_Swallowing > 2` (deglució normal o problemes lleus sense canvi de dieta).

*(En els benchmarks d'investigació de [`src/train_voice.py`](../src/train_voice.py) i [`docs/veu.md`](veu.md) també s'avaluen altres objectius com `Q3 ≤ 3`, `Q1 ≤ 3`, `FVC% < 70%`, `bulbar3` i `ALS vs HC`, però el model de l'app prediu específicament `Q3_Swallowing ≤ 2`.)*

---

## 2. Features que ens donen a `VOC-ALS.xlsx` i què representen

El full de càlcul original inclou metadades clíniques i **55 variables acústiques extretes amb Praat**:

### A. 55 variables Praat donades (`5 mesures × 11 tasques`)
Es calculen sobre les 5 vocals (`A, E, I, O, U`), les 3 DDK (`PA, TA, KA`) i 3 tasques de parla connectada (`monologue`, `reading`, `weekdays`):

| Mesura | Què representa fisiològicament |
|---|---|
| `meanF0Hz_*` | Freqüència fonamental mitjana (to de la veu en Hz). |
| `stdevF0Hz_*` | Desviació estàndard de la `F0` (inestabilitat del to). |
| `HNR_*` | *Harmonics-to-Noise Ratio*: relació entre energia harmònica i soroll (veu clara vs bufec/ronquera). |
| `localJitter_*` | Variació cicle a cicle de la freqüència/període glòtic (microinestabilitat de les cordes vocals). |
| `localShimmer_*` | Variació cicle a cicle de l'amplitud glòtica. |

### B. Variables clíniques i demogràfiques de l'Excel
Inclouen `Age (years)`, `Sex`, `Category`, `OnsetRegion`, `FVC%`, `ALSFRS-R_TotalScore`, subescales `ALSFRS-R_*`, força muscular (`MRC_*`), signes de motoneurona superior (`PUMNS_*`), `KingClinicalStage` i `Cantagallo_Questionnaire`.

### Per què descartem les 55 de l'Excel i les clíniques al model de l'app
- Les 55 mesures de Praat només arriben a una **AUC de 0,670** en `Q3 ≤ 2`, perquè són mesures puntuals que **no capturen ni la durada de fonació (MPT), ni el ritme sil·làbic DDK, ni la forma espectral (MFCC)**.
- Tampoc no incloem l'edat ni variables clíniques al model final de veu (excloent `mpt_to_age_ratio` del pipeline de producció) perquè l'alerta de veu sigui **100% acústica** i independent.

---

## 3. Com fem els nostres 59 features acústics i què són

El nostre pipeline DSP propi ([`src/voice_features.py`](../src/voice_features.py)) processa directament els 8 `.wav` en **SciPy/NumPy** (sense dependre de `librosa` a producció):

1. **Preprocés del senyal (`extract_signal`):**
   - Conversió a mono `float32` i remostreig a **16 kHz** (`TARGET_SR = 16000`).
   - Normalització pel pic d'amplitud i retall dels silencis inicials/finals per sota de `-30 dB` (`_trim_silence`).
   - Detecció d'intervals actius per sobre de `-25 dB` (`_active_intervals`).
   - Càlcul de la STFT (`N_FFT = 2048`, `HOP_LENGTH = 256`).
2. **Agregació per participant (`_aggregate_participant_features`):**
   Les variables de cada gravació s'agreguen per persona en **59 biomarcadors acústics** (36 de vocals + 23 de DDK).

### Bloc 1: Vocals sostingudes (`vowel_*`, 36 variables sobre `A/E/I/O/U`)
- **Temps Màxim de Fonació (MPT) i silenci (4):**
  - `vowel_mpt_mean`, `vowel_mpt_max`, `vowel_mpt_std`: durada activa de fonació (s). Reflecteix suport respiratori i capacitat de tancament glòtic.
  - `vowel_silence_ratio_mean`: proporció de silenci respecte a la durada total.
- **Freqüència fonamental `F0` (5, estimada amb algoritme YIN CMNDF entre 60–400 Hz):**
  - `vowel_f0_mean`, `vowel_f0_mean_std`, `vowel_f0_std_mean`, `vowel_f0_iqr_mean`: nivell i variabilitat/tremolor del to vocal.
  - `vowel_voiced_frac_mean`: fracció de trames sonores detectades.
- **Energia i fatiga vocal (4):**
  - `vowel_rms_mean`, `vowel_rms_std_mean`: nivell i estabilitat de l'energia RMS.
  - `vowel_rms_decay_mean`, `vowel_rms_decay_std`: pendent de decaïment de l'energia en dB al llarg de la vocal (mesura directa de fatiga vocal/respiratòria).
- **Espectre i qualitat glòtica (7):**
  - `vowel_spec_centroid_mean`, `vowel_spec_centroid_std_mean`: centre de gravetat espectral (brillantor/ressonància) i la seva estabilitat.
  - `vowel_spec_flatness_mean`: grau de soroll blanc vs estructura tonal (detecta veu bufada o afònica).
  - `vowel_spec_rolloff_mean`: freqüència sota la qual es concentra el 85% de l'energia espectral.
  - `vowel_zcr_mean`: taxa de passos per zero del senyal.
  - `vowel_h1_h2_mean`, `vowel_h1_h2_std`: ràtio logarítmica d'energia entre banda baixa (`60–400 Hz`) i banda alta (`1000–4000 Hz`), proxy de bufec i tancament glòtic incomplet.
- **Timbre / tracte vocal — 8 primers MFCCs (16):**
  - `vowel_mfcc_{1..8}_mean` i `vowel_mfcc_{1..8}_std`: mitjana i desviació estàndard dels 8 primers coeficients cepstrals en escala Mel (40 filtres amb normalització de Slaney), que capturen la forma del tracte vocal i la qualitat articulatòria.

### Bloc 2: Tasques diadococinètiques DDK (`ddk_*`, 23 variables sobre `PA/TA/KA`)
Les consonants oclusives repetides (`pa-ta-ka`) es segmenten detectant pics d'inici sil·làbic (*onsets*) combinant flux espectral i increment d'RMS (`_detect_ddk_onsets`, separació mínima `80 ms`):
- **Ritme i regularitat sil·làbica (6):**
  - `ddk_rate_mean`, `ddk_rate_min`, `ddk_rate_std`: taxa de síl·labes per segon (velocitat articulatòria).
  - `ddk_n_syllables_mean`: nombre mitjà de síl·labes detectades.
  - `ddk_isi_mean`: interval mitjà entre síl·labes consecutives (s).
  - `ddk_isi_cv_mean`: coeficient de variació de l'interval entre síl·labes (irregularitat rítmica/atàxia o fatiga bulbar).
- **Suport i energia DDK (4):**
  - `ddk_mpt_mean`, `ddk_silence_ratio_mean`, `ddk_rms_mean`, `ddk_rms_decay_mean`.
- **Espectre i MFCCs DDK (12):**
  - `ddk_spec_centroid_mean`, `ddk_spec_flatness_mean`, `ddk_spec_rolloff_mean`, `ddk_zcr_mean`.
  - `ddk_mfcc_{1..4}_mean` i `ddk_mfcc_{1..4}_std` (primers 4 coeficients MFCC).
- **Ràtio articulatòria anterior vs posterior (1):**
  - `ddk_pa_vs_ka_ratio`: quocient entre la taxa de `/pa/` (articulació labial anterior) i `/ka/` (articulació velar posterior, més vinculada a la base de la llengua i la fase orofaríngia de la deglució).

---

## 4. Com funciona el model i com s'entrena (V0 vs V5)

- **Arquitectura:** `SimpleImputer(strategy="median")` → `StandardScaler()` → `LogisticRegression(C=1/alpha, max_iter=500)`.
- **Selecció d'hiperparàmetres:** dins de cada partició externa (5 folds estratificats per participant), una validació creuada interna de 3 folds tria `alpha ∈ {10, 100, 1000}` minimitzant el **Brier score** (`experiments/audio_compare.py`).
- **Model robust V5 (`voice_aug.joblib`, actiu a l'app):**
  - Durant l'entrenament, cada pacient s'acompanya d'una **còpia augmentada amb soroll** (`lfilter([1], [1, -0.75])`, SNR uniforme entre `12` i `24 dB`), sempre mantenint original i còpia al mateix fold.
  - En inferència (`predict_voice(..., robust=True)`), **no s'afegeix soroll**: si la gravació té freqüència de mostreig > 8 kHz s'ajusta la banda (`match_source_band`) per fer-la compatible amb condicions reals de micròfon/telèfon.
- **Rendiment observat (102 pacients ELA, 18 positius):**
  - **V0 (net):** AUC **0,808** (`p = 0,0099` en 100 permutacions).
  - **V5 (net):** AUC **0,815** [IC 95%: 0,68–0,92].
  - **V5 amb so de telèfon simulat:** AUC **0,814** (mentre que V0 cau a `0,581`).

---

## 5. Ús a l'aplicació (`Alè`)

1. **Validació i control de qualitat (`src/audio_quality.py`, `webapp/server.py`):**
   - El pacient grava les 8 tasques (`POST /api/voice`). Es comprova que els 8 fitxers siguin diferents (SHA-256), no siguin buits ni constants, durin ≤ 60 s, i tinguin freqüència de mostreig entre 8 i 96 kHz.
   - S'emeten avisos tècnics orientatius (`low_level`, `very_short`, `clipped`, `dc_offset`, `few_onsets`, `low_voiced_fraction`).
2. **Seguiment intrapersonal a casa:**
   - Cada persona es compara amb **ella mateixa**: 2 gravacions de pràctica, 3 de referència, i un llindar personal igual a `referència + 0,32` (canvi mínim detectable, mètode de Stipancic 2018).
   - Una gravació per sobre del llindar genera un avís de canvi; dues seguides disparen una alerta al panell del metge, que pot escoltar els àudios directament abans de decidir.
