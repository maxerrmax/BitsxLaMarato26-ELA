# Domini Menjar (Nutrició i Gastrostomia) — Experimentació, Robustesa i Models Finals

## 1. Objectiu i Etiquetatge
A PRO-ACT no hi ha una columna directa de «data de gastrostomia». Construïm **tres etiquetes complementàries** per separar **procediment/decisió clínica** de **necessitat clínica**, totes tractant la **mort (`Death_Days`) com a risc competitiu** (incidència acumulada d'Aalen–Johansen, mai censura ingènua) i censurades per intervals `[tlo, thi]`:

| Etiqueta | Tipus | Definició | Pacients en risc (`train` / `test`) |
|---|---|---|---|
| **`gastro_proc`** | Procediment | `Q5b` informat sense `Q5a` o `Q3_Swallowing <= 1`, refinat amb dates exactes d'`ADVERSEEVENTS` (`+218` refinats, `+12` nous) | 7.382 / 1.843 |
| **`deglucio2`** | Necessitat clínica | `Q3_Swallowing <= 2` (canvis de consistència) | 6.704 / 1.687 |
| **`pes5`** | Necessitat clínica | Pèrdua de pes `>= 5%` respecte al primer pes registrat | 6.639 / 1.663 |

- **Prevenció de fuites:** partició fixa per pacient (`subject_id`: 80% `train` en 5 folds estratificats + 20% `test` *hold-out*), `Q5a`/`Q5b`/`R_3` exclosos dels predictors, i tots els *landmarks* ($L$) estrictament anteriors a l'esdeveniment (`L <= tlo` i `L < T_ev`) amb totes les features calculades amb `t <= L` (detalls a [`metodologia_etiquetes_i_fuites.md`](metodologia_etiquetes_i_fuites.md)).
- **Protocol rigorós:** totes les iteracions de features, hiperparàmetres, robustesa i selecció de models s'han fet **exclusivament en 5-fold CV dins `train`**. El conjunt `test` (20%) només s'ha avaluat **un sol cop** al final (`src/train_final.py`).

---

## 2. Què hem provat en 5-fold CV i què ha funcionat (o no)

### Iteració 1 — Ablació progressiva de features ([`exp1_feature_ablation.py`](../experiments/exp1_feature_ablation.py))
Vam auditar les taules de `train` i vam comprovar l'impacte d'afegir grups de variables pas a pas sobre `v1_base` (35 features inicials):

| Conjunt | Què afegeix | `gastro_proc` AUC 6m (HGB / Log) | `deglucio2` AUC 6m (HGB / Log) | `pes5` AUC 6m (HGB / Log) |
|---|---|---:|---:|---:|
| `v1_base` (35) | ALSFRS, pendents globals, FVC, pes | 0.8848 / 0.8775 | 0.8755 / 0.8671 | 0.7752 / 0.7590 |
| `v2_svc` (41) | Unifica **FVC + SVC** (cobertura 65% → **93.2%**) | 0.8866 / 0.8808 | 0.8768 / 0.8686 | 0.7757 / 0.7619 |
| `v3_vitals` (46) | **BMI** (`Height` 77%), freq. respiratòria, pols | 0.8870 / 0.8808 | **0.8770** / 0.8691 | 0.7768 / 0.7647 |
| `v4_labs` (54) | **Albumin** (76%), **Creatinine** (85%), Bicarbonate, Chloride, Hb | 0.8883 / 0.8814 | 0.8762 / 0.8694 | 0.7782 / 0.7652 |
| **`v5_full` (61)** | **Pendents recents 90d, acceleració, `bulbar_ratio`, El Escorial** | **0.8889 / 0.8814** | 0.8764 / **0.8699** | **0.7796 / 0.7657** |

- **Per què funciona:** unificar FVC+SVC recupera el 30% de pacients sense FVC; l'albúmina i la creatinina capturen estat nutricional i massa muscular; els pendents recents a 90 dies detecten canvis d'acceleració.
- **Decisió:** congelar `v5_full` (61 features) com a conjunt complet.

### Iteració 2 — 6 famílies explicables + Restriccions Monotòniques ([`exp2_mn5_cv_benchmark.py`](../experiments/exp2_mn5_cv_benchmark.py))
Sobre `v5_full` a MareNostrum 5 (5-fold CV, 148 configuracions per objectiu):

| Família (5-fold CV) | `gastro_proc` AUC 6m / ECE | `deglucio2` AUC 6m / ECE | `pes5` AUC 6m / ECE | Explicabilitat |
|---|---:|---:|---:|---|
| **Logistic (L1/L2/EN)** | 0.885 / 0.0205 | 0.872 / 0.0233 | 0.772 / 0.0449 | Coeficients log-odds lineals |
| **Spline GAM** | 0.882 / **0.0087** | 0.873 / 0.0168 | 0.772 / 0.0171 | Corbes suaus additives 100% *glass-box* |
| **Decision Tree únic** | 0.855 / 0.0074 | 0.850 / 0.0113 | 0.754 / 0.0208 | Regles `if/else` directes, però perd AUC |
| **HistGBM (petit, `depth=2–4`)** | 0.890 / **0.0053** | 0.877 / 0.0101 | 0.783 / 0.0162 | Interaccions baixes + importància permutació |
| **HistGBM Mono** | 0.887 / **0.0053** | 0.876 / **0.0076** | 0.777 / **0.0151** | **Monotonia clínica garantida** (`Q3↓, VC↓, pes↓, Alb↓, Edat↑ → risc↑`) |
| **XGBoost (`depth=4–5`)** | **0.892 / 0.0051** | **0.880 / 0.0068** | **0.785 / 0.0126** | Millor discriminació i calibració global |
| **Lizio 2026 (AF-PM)** *(amb FVC)* | 0.856 / **0.0897** | — | — | Baseline publicat (sobreestima risc 2×) |

![Resum CV Domini Menjar](../results/experiments/exp2_cv_benchmark/fig_summary_menjar_cv.png)

### Iteració 3 — Xarxa Seqüencial Cronològica (`TemporalAttentionGRU` en GPU H100, [`exp3_sequence_gru_cv.py`](../experiments/exp3_sequence_gru_cv.py))
Vam provar un model seqüencial real que rep les últimes 12 visites cronològiques $[t_0, \dots, t-2, t-1, t]$ amb $\Delta t$, màscara de buits i atenció temporal:
- **Resultat CV (6m):** `gastro_proc` **AUC 0.8835** (ECE 0.0104), `deglucio2` **0.8663** (ECE 0.0142), `pes5` **0.7646** (ECE 0.0166).
- **Què ens diu l'atenció temporal:** el **53–56%** del pes recau en la visita actual `t`, **24%** en `t-1`, **15%** en `t-2` i **10%** en `t-3`.
- **Per què NO guanya als arbres petits / Spline GAM:** en dades clíniques tabulars amb visites irregulars i 35–65% de buits en analítiques/VC, els arbres amb gestió nativa de `NaN` i pendents explícits (`v5_full`) capturen més senyal amb millor calibració (+0.009 a +0.020 AUC sobre el GRU) i molta més explicabilitat.

---

## 3. Tests de Robustesa per Hiperparàmetres i Explicabilitat (CV)
- **Altiplà d'hiperparàmetres (Heatmaps 2D):**
  - A `gastro_proc` i `deglucio2`, **100%** de les configuracions de `Logistic`, `Spline GAM`, `HistGBM (estructura)` i `XGBoost` queden dins `<= 0.005` del millor AUC (`DE = 0.0005–0.0017`).
  - Els arbres **més petits (`depth=2–3, leaf=200–800`)** donen millor calibració que arbres profunds (`depth=5–6`).
  - Un **Decision Tree únic** és inestable (`rang AUC 0.044–0.062`, només 13% dins 0.005).
- **Parsimònia (`61 vs 12 vs 5` variables):** a `gastro_proc`, amb només **12 variables clíniques** (`clinical_core_menjar`) `HistGBM` manté **AUC 0.878 / ECE 0.0054**, i amb **5 variables de consulta** (`Q3, bulbar3, vc_L, pes_canvi_pct, edat`) arriba a **0.868 / ECE 0.0037** — encara superant Lizio 2026 (`0.856 / ECE 0.0897`).
- **Multi-seed (`seeds 0..4`):** variància pràcticament nul·la (`XGBoost` `0.8922 ± 0.0002`, `HistGBM Mono` `0.8878 ± 0.0006`).
- **Censura per intervals (`mid / hi / lo`) i subgrups:** el rànquing entre models es manté estable en tots els modes de censura i en tots els subgrups (bulbar/no bulbar, sexe, ALSFRS-R/antiga, progressors ràpids/lents, 1a visita vs seguiment).

Heatmaps i explicabilitat de `gastro_proc` (tots els objectius a [`cv_benchmark_summary.md`](../results/experiments/exp2_cv_benchmark/cv_benchmark_summary.md)):
- ![Heatmap Logistic](../results/experiments/exp2_cv_benchmark/gastro_proc/plots/heatmap_logistic.png)
- ![Heatmap HistGBM estructura](../results/experiments/exp2_cv_benchmark/gastro_proc/plots/heatmap_hgb_struct.png)
- ![Efectes parcials Spline GAM](../results/experiments/exp2_cv_benchmark/gastro_proc/plots/fig_spline_partial_effects.png)
- ![Coeficients Logistic](../results/experiments/exp2_cv_benchmark/gastro_proc/plots/fig_logistic_coefs.png)

---

## 4. Avaluació Final Única sobre el Conjunt `test` (20% Hold-Out, [`src/train_final.py`](../src/train_final.py))

| Objectiu | Model congelat | AUC 3m | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m | Pred / Obs AJ 6m |
|---|---|---:|---:|---:|---:|---:|---|
| **`gastro_proc`** | **XGBoost** (`d=4, λ=0.5`) | **0.900** | **0.900** | 0.896 | 0.0162 | 0.0879 | 0.106 / 0.109 |
| **`gastro_proc`** | **HistGBM Mono** (`d=3, leaf=500`) | 0.900 | 0.899 | **0.897** | **0.0159** | **0.0873** | 0.107 / 0.109 |
| **`gastro_proc`** | **Spline GAM** (`k=3, C=0.05`) | 0.892 | 0.895 | 0.890 | 0.0212 | 0.0901 | 0.105 / 0.109 |
| `gastro_proc` *(FVC)* | *Lizio 2026 (AF-PM)* vs *HistGBM Mono* | — | *0.869* vs **0.882** | — | *0.0978* vs **0.0219** | *0.1087* vs **0.0988** | *0.210* vs **0.108** *(obs 0.112)* |
| **`deglucio2`** | **XGBoost** (`d=5, λ=0.5`) | **0.892** | **0.891** | **0.892** | **0.0205** | **0.1155** | 0.174 / 0.184 |
| **`deglucio2`** | **HistGBM Mono** (`d=3, leaf=200`) | 0.891 | 0.889 | 0.888 | 0.0227 | 0.1170 | 0.174 / 0.184 |
| **`pes5`** | **XGBoost** (`d=5, λ=2.0`) | **0.806** | **0.777** | **0.763** | 0.0190 | **0.1842** | 0.280 / 0.299 |
| **`pes5`** | **HistGBM Mono** (`d=4, leaf=400`) | 0.798 | 0.770 | 0.747 | **0.0150** | 0.1870 | 0.278 / 0.299 |

### Finestra Clínica d'Alerta («Ni massa aviat, ni massa tard») a `test`
- **`gastro_proc` (`HistGBM Mono`, llindar $\tau = 0.15$ sobre `CIF_6m`):** detecta el **83.9%** dels pacients abans de la gastrostomia amb una mediana d'antelació de **4.6 mesos**, **46.5%** dins la finestra clínica òptima (`1–6m`), només `10.5%` massa aviat (`>9m`), i un **error temporal esperat (MAE) de 2.55 mesos**.
- **`deglucio2` (`HistGBM Mono`, $\tau = 0.20$):** **89.4%** detectats, **51.5%** dins la finestra `1–6m`, mediana **3.4 mesos**, **MAE temporal = 2.60 mesos**.

![Calibració final a test](../results/final/plots/fig_final_calibration_test.png)

![Finestra clínica d'alerta a test](../results/final/plots/fig_alert_timing_test.png)

### Recomanació clínica final per a Menjar
- **Model principal recomanat per a consulta:** **`HistGBM Mono`** (`AUC 0.899` a 6m, `0.897` a 12m, millor Brier `0.0873` i millor ECE `0.0159` a `gastro_proc`, amb **garantia matemàtica de monotonia clínica**), acompanyat del **`Spline GAM`** (`AUC 0.895`) per visualitzar corbes suaus explicables per variable.
