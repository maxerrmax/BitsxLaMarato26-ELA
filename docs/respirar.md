# Domini Respirar (VNI i Capacitat Vital) + Model Conjunt — Experimentació, Robustesa i Models Finals

## 1. Objectiu i Auditoria d'Etiquetatge
Per respondre *«quan s'arribarà als criteris de VNI i si la respiració es deteriorarà abans que la nutrició?»*, hem construït i auditat en 5-fold CV **dues etiquetes respiratòries** (amb la **mort** com a risc competitiu) i **dos models conjunts de 4 classes**:

| Etiqueta | Tipus | Definició | Pacients en risc (`train` / `test`) |
|---|---|---|---|
| **`vni_proc`** | Procediment (VNI) | `R_3_Respiratory_Insufficiency <= 3` (ALSFRS-R) o `Q10_Respiratory <= 1` (ALSFRS antiga) | 7.261 / 1.817 |
| **`vc50`** | Necessitat clínica | **Capacitat Vital (`FVC` o `SVC`) < 50% predita** (unificant `F_PROACT_FVC` + `F_PROACT_SVC`) | **4.990 / 1.261** *(+59% vs FVC sol!)* |
| **`joint_proc`** | Conjunt 4 classes | Primer esdeveniment: `gastro_proc` vs `vni_proc` vs `mort` vs censura | 7.136 / 1.783 |
| **`joint_nec`** | Conjunt 4 classes | Primer esdeveniment: `deglucio2` vs `vc50` vs `mort` vs censura | 4.455 / 1.081 |

### Decisions d'etiquetatge basades en 5-fold CV ([`exp1_feature_ablation.py`](../experiments/exp1_feature_ablation.py))
1. **Unificar `FVC + SVC` (Gran millora!):** a PRO-ACT, 2.330 pacients de `train` (30% de la cohort) no tenen `FVC` però sí `SVC` (91.7% amb `% predicted` informat). Unificar-les en **Capacitat Vital (`VC`)** fa saltar la cobertura pulmonar del **65.1% al 93.2%** i augmenta la cohort de necessitat respiratòria (`vc50` vs `fvc50`) de `3.138` a **`4.990` pacients (+622 esdeveniments en `train`)**.
2. **Refinament de `vni_proc` amb `ADVERSEEVENTS` (Descartat!):** vam provar d'incorporar dates d'esdeveniments adversos (`BiPAP`, `Tracheostomy`, `Mechanical ventilation`), però només afectava 14 pacients (`+3` casos nets) i empitjorava lleugerament la CV (`AUC 0.8457 → 0.8448`, `ECE 0.0103 → 0.0120`). Per tant, mantenim `vni_proc` net d'ALSFRS.

---

## 2. Què hem provat en 5-fold CV i què ha funcionat (o no)

### Iteració 1 — Ablació progressiva de features ([`exp1_feature_ablation.py`](../experiments/exp1_feature_ablation.py))
Cada nou grup de biomarcadors fisiològics ha aportat millores substancials en 5-fold CV:

| Conjunt | Què afegeix | `vni_proc` AUC 6m (HGB / Log) | `vc50` AUC 6m (HGB / Log) |
|---|---|---:|---:|
| `v1_base` (35) | ALSFRS, pendents globals, FVC sol, pes | 0.8280 / 0.8070 | 0.8368 / 0.8227 |
| `v2_svc` (41) | **FVC + SVC unificats** (`vc_L, vc_pct, vc_rel, pend_vc_L`) | 0.8396 / 0.8237 *(+0.017)* | 0.8805 / 0.8679 *(+0.045!)* |
| `v3_vitals` (46) | **Freqüència respiratòria** (74%), pols, BMI | 0.8423 / 0.8282 | 0.8797 / 0.8674 |
| `v4_labs` (54) | **Bicarbonate** (68%), **Chloride** (78%), Creatinine, Albumin, Hb | 0.8453 / 0.8321 | 0.8810 / 0.8686 |
| **`v5_full` (61)** | **Pendents 90d, acceleració, `bulbar_ratio`, El Escorial** | **0.8457 / 0.8321** *(+0.018/+0.025)* | **0.8813 / 0.8686** *(+0.045!)* |

- **Per què funciona tan bé en respiració:** a banda d'unificar `FVC + SVC`, el **bicarbonat sèric** i el **clorur** són marcadors bioquímics directes d'hipercàpnia crònica (retenció de $CO_2$ per debilitat diafragmàtica), sovint elevats abans que el pacient noti dispnea severa.

### Iteració 2 — 6 famílies explicables + Restriccions Monotòniques ([`exp2_mn5_cv_benchmark.py`](../experiments/exp2_mn5_cv_benchmark.py))

| Família (5-fold CV) | `vni_proc` AUC 6m / 12m | `vni_proc` ECE 6m | `vc50` AUC 6m / 12m | `vc50` ECE 6m |
|---|---:|---:|---:|---:|
| **Ackrivo 2019** *(baseline 6 vars)* | 0.790 / 0.818 | 0.0141 | 0.859 / 0.848 | 0.0219 |
| **Logistic (L1/L2/EN)** | 0.834 / 0.840 | 0.0132 | 0.872 / 0.874 | 0.0170 |
| **Spline GAM** | 0.835 / 0.841 | 0.0123 | 0.873 / 0.875 | 0.0144 |
| **Decision Tree únic** | 0.796 / 0.805 | **0.0077** | 0.862 / 0.843 | 0.0141 |
| **HistGBM (petit, `depth=3–5`)** | 0.846 / 0.848 | 0.0104 | 0.884 / 0.884 | 0.0121 |
| **HistGBM Mono** *(monotonia clínica)* | 0.843 / 0.846 | 0.0120 | 0.883 / 0.882 | 0.0124 |
| **XGBoost (`depth=4–5`)** | **0.850 / 0.854** | 0.0114 | **0.885 / 0.886** | **0.0112** |

![Resum CV Domini Respirar](../results/experiments/exp2_cv_benchmark/fig_summary_respirar_cv.png)

### Iteració 3 — Xarxa Seqüencial (`TemporalAttentionGRU` en GPU H100, [`exp3_sequence_gru_cv.py`](../experiments/exp3_sequence_gru_cv.py))
- **Resultat CV (6m):** `vni_proc` **AUC 0.8255** (ECE 0.0115), `vc50` **AUC 0.8549** (ECE 0.0144).
- **Conclusió:** igual que en nutrició, el GRU seqüencial queda **-0.025 a -0.030 AUC** per sota d'`XGBoost` / `HistGBM Mono` amb `v5_full` perquè la presència intermitent de proves pulmonars (`FVC`/`SVC`) i analítiques (`Bicarbonate`) s'aprofita molt millor amb arbres amb gestió nativa de buits i pendents explícits.

---

## 3. Robustesa per Hiperparàmetres i Explicabilitat (CV)
- **Altiplà pla:** a `vc50`, el **100%** de les configs de `Logistic`, `Spline GAM`, `HistGBM (estructura)` i `HistGBM Mono` i el **93.8%** d'`XGBoost` estan dins `<= 0.005` del millor AUC (`DE = 0.0006–0.0019`).
- **Parsimònia (`61 vs 12 vs 5` variables):** a `vni_proc`, `clinical_core_respirar` (12 variables: dispnea, ortopnea, bulbar, motor, `vc_L/pct/rel/pend`, `resp_rate`, `bicarbonate`, edat, temps) manté **AUC 0.838** (vs 0.846 complet, i +0.048 sobre Ackrivo 2019!).
- **Multi-seed (`seeds 0..4`):** `vni_proc` `XGBoost` `0.8501 ± 0.0007`, `vc50` `XGBoost` `0.8855 ± 0.0002`.
- **Censura per intervals (`mid / hi / lo`) i subgrups:** el rendiment es manté sòlid tant en inici bulbar (`vc50` AUC 0.844) com no bulbar (`0.891`), homes/dones, i progressors lents (`vni_proc` 0.856, `vc50` 0.889).

Heatmaps i explicabilitat de `vni_proc` (tots els objectius a [`cv_benchmark_summary.md`](../results/experiments/exp2_cv_benchmark/cv_benchmark_summary.md)):
- ![Heatmap Logistic VNI](../results/experiments/exp2_cv_benchmark/vni_proc/plots/heatmap_logistic.png)
- ![Heatmap HistGBM VNI](../results/experiments/exp2_cv_benchmark/vni_proc/plots/heatmap_hgb_struct.png)
- ![Efectes parcials Spline GAM VNI](../results/experiments/exp2_cv_benchmark/vni_proc/plots/fig_spline_partial_effects.png)
- ![Importància permutació HGB VNI](../results/experiments/exp2_cv_benchmark/vni_proc/plots/fig_hgb_perm_importance.png)

---

## 4. Avaluació Final Única sobre el Conjunt `test` (20% Hold-Out, [`src/train_final.py`](../src/train_final.py))

### Models respiratoris individuals a `test`

| Objectiu | Model congelat | AUC 3m | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m | Pred / Obs AJ 6m |
|---|---|---:|---:|---:|---:|---:|---|
| **`vni_proc`** | **XGBoost** (`d=4, λ=10`) | **0.851** | **0.848** | **0.857** | **0.0110** | **0.1034** | 0.120 / 0.119 |
| **`vni_proc`** | **HistGBM Mono** (`d=3, leaf=800`) | 0.846 | 0.843 | 0.852 | 0.0120 | 0.1052 | 0.121 / 0.119 |
| **`vni_proc`** | **Spline GAM** (`k=4, C=0.05`) | 0.834 | 0.838 | 0.848 | 0.0140 | 0.1052 | 0.118 / 0.119 |
| `vni_proc` | *Ackrivo 2019 (baseline)* | *0.790* | *0.793* | *0.822* | *0.0184* | *0.1173* | 0.120 / 0.119 |
| **`vc50`** | **XGBoost** (`d=5, λ=2`) | **0.907** | **0.898** | **0.874** | 0.0311 | **0.1243** | 0.192 / 0.226 |
| **`vc50`** | **HistGBM Mono** (`d=3, leaf=500`) | 0.906 | 0.896 | 0.873 | 0.0318 | 0.1256 | 0.193 / 0.226 |
| **`vc50`** | **Spline GAM** (`k=3, C=0.05`) | 0.898 | 0.884 | 0.860 | **0.0274** | 0.1315 | 0.188 / 0.226 |
| `vc50` | *Ackrivo 2019 (baseline)* | *0.884* | *0.872* | *0.858* | *0.0435* | *0.1428* | 0.218 / 0.226 |

### Model Conjunt de Dues Vies a `test` («La respiració es deteriorarà abans?»)

| Model conjunt (`test`) | Família | Nutrició AUC 6m | Respiració AUC 6m | Mort AUC 6m | **AUC «Respiració abans que Nutrició» (12m)** |
|---|---|---:|---:|---:|---:|
| **`joint_proc`** (`n=6.833`) | **XGBoost** | **0.910** | **0.856** | **0.931** | **0.868** *(704 Resp. vs 756 Nutr.)* |
| **`joint_proc`** (`n=6.833`) | **HistGBM** | 0.907 | 0.850 | **0.933** | **0.865** |
| **`joint_proc`** (`n=6.833`) | **Spline GAM** | 0.904 | 0.843 | 0.920 | **0.859** |
| **`joint_nec`** (`n=3.509`) | **XGBoost** | **0.872** | **0.900** | 0.911 | **0.858** *(488 Resp. vs 593 Nutr.)* |
| **`joint_nec`** (`n=3.509`) | **HistGBM** | 0.872 | 0.897 | **0.917** | **0.856** |

![Resum models conjunts CV](../results/experiments/exp2_cv_benchmark/fig_summary_joint_cv.png)

### Finestra Clínica d'Alerta («Ni massa aviat, ni massa tard») a `test`
- **`vni_proc` (`XGBoost`, $\tau = 0.15$):** **78.5%** detectats abans de la VNI, mediana **4.4 mesos**, **45.2%** dins la finestra òptima `1–6m`, **MAE temporal = 2.63 mesos**.
- **`vc50` (`XGBoost`, $\tau = 0.25$):** **89.2%** detectats, **56.1%** dins finestra òptima `1–6m`, mediana **3.2 mesos**, **MAE temporal = 2.31 mesos**.

### Recomanació clínica final per a Respirar i Model Conjunt
- **Respirar (`vni_proc` / `vc50`):** **`XGBoost`** (`depth=4–5`) o **`HistGBM Mono`** (`depth=3`, pràcticament empatat amb monotonia clínica garantida), superant **Ackrivo 2019** en **+0.055 AUC** (`vni_proc`) i **+0.026 AUC** (`vc50`).
- **Decisió conjunta de la finestra de gastrostomia (`joint_proc`):** **`XGBoost`** (`AUC 0.910` Gastro, `0.856` VNI, `0.931` Mort, **`0.868`** en predir *«Respiració abans que Nutrició»*), combinat amb `Spline GAM` (`0.859`) per a l'explicabilitat visual a consulta.
