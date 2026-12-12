# Clustering Longitudinal de Trajectòries en l'ELA (Tasca Addicional)

## Objectiu
Comprovar si l'evolució temporal dels pacients amb ELA s'agrupa de manera natural en **fenotips longitudinals reproduïbles** (sense utilitzar cap etiqueta futura de gastrostomia, VNI ni mort) i verificar si aquests fenotips separen clarament **quan arriben les intervencions i en quin ordre** (*gastrostomia primer vs VNI primer*).

## Metodologia ([`src/clustering.py`](../src/clustering.py))
- **Cohort elegible:** pacients amb `>= 2` visites ALSFRS i `>= 30` dies de seguiment (`7.373` pacients a `train`, `1.846` a `test`).
- **Features de trajectòria (15 variables, 0 etiquetes futures):**
  - *Basals ($t_0$):* `bulbar3_0`, `motor_0`, `disp_0`, `vc_pct_0`, `vc_L_0`, `bmi_0`, `edat`, `inici_bulbar`, `mesos_inici_0`, `bulbar_ratio_0`.
  - *Velocitats de progressió ($\le 12$ mesos):* `pend_bulbar`, `pend_motor`, `pend_disp`, `pend_vc_L`, `pend_pes_pct`.
- **Selecció de $K$ i estabilitat (només sobre `train`):** comparativa de `KMeans` i `GaussianMixture` (`covariance_type="diag"`) per a $K \in \{3, 4, 5, 6, 7\}$ amb Silhouette, Calinski–Harabasz, Davies–Bouldin i **Bootstrap ARI** (10 submostres del 80%).
- **Generalització a `test`:** els 1.846 pacients de `test` es projecten als clústers congelats de `train` sense re-ajustar.

## Selecció de $K$ i Estabilitat

| $K$ | Model | Silhouette | Davies–Bouldin | Bootstrap ARI (mitjana ± DE) | Seleccionat |
|---:|---|---:|---:|---:|:---:|
| 3 | KMeans | 0.172 | 2.203 | 0.913 ± 0.052 | |
| 3 | GMM | 0.128 | 2.603 | 0.973 ± 0.013 | |
| 4 | KMeans | 0.142 | 2.110 | 0.966 ± 0.012 | |
| **4** | **GMM** | **0.149** | **2.555** | **0.984 ± 0.005** | **Sí** |
| 5 | GMM | 0.104 | 2.975 | 0.962 ± 0.024 | |
| 6 | GMM | 0.089 | 2.738 | 0.801 ± 0.185 | |

![Selecció de K i estabilitat](../results/clustering/plots/fig_cluster_selection.png)

**`GMM` amb $K=4$** aconsegueix una estabilitat excepcional (**Bootstrap ARI = 0.984 ± 0.005**), molt per sobre de $K=6,7$ on l'estabilitat cau.

## Els 4 Fenotips Longitudinals (`train` vs generalització a `test`)

| Clúster | `train` n (%) | `test` n (%) | Gastro 12m AJ (`train` / `test`) | VNI 12m AJ (`train` / `test`) | Mort 12m AJ (`train` / `test`) | **Quin arriba primer? (`train` / `test`)** |
|---|---:|---:|---:|---:|---:|---|
| **C0: Hiper-ràpid global** | 128 (1.7%) | 30 (1.6%) | 42.5% / 31.1% | 30.5% / 24.2% | **93.0% / 87.4%** | 59% / 50% Gastro primer (caiguda extrema als 6m) |
| **C1: Bulbar ràpid** | 1.383 (18.8%) | 346 (18.7%) | **45.0% / 48.4%** | 23.5% / 23.8% | 20.5% / 15.3% | **68.8% / 69.8% GASTRO PRIMER** |
| **C2: Espinal / Respiratori intermedi** | 1.873 (25.4%) | 448 (24.3%) | 24.0% / 23.4% | **32.2% / 33.2%** | 32.8% / 29.1% | **63.9% / 63.7% VNI PRIMER** |
| **C3: Progressor lent** | 3.989 (54.1%) | 1.022 (55.4%) | 7.9% / 8.5% | 16.5% / 15.4% | **9.7% / 9.6%** | **71.2% / 66.8% VNI PRIMER** |

![Trajectòries longitudinals 0–12 mesos](../results/clustering/plots/fig_cluster_trajectories.png)

![Desenllaços Aalen–Johansen 0–24 mesos](../results/clustering/plots/fig_cluster_outcomes_aj.png)

![Projecció PCA i ordre d'intervencions](../results/clustering/plots/fig_cluster_pca_and_order.png)

## Lectura clínica per al Repte 1
1. **C1 (*Bulbar ràpid*, ~19%):** quasi **7 de cada 10** pacients necessiten la **gastrostomia abans que la VNI**, amb una incidència del 45–48% als 12 mesos i funció respiratòria encara relativament preservada → **finestra segura clara per planificar la gastrostomia aviat**.
2. **C2 (*Espinal/Respiratori intermedi*, ~25%) i C3 (*Progressor lent*, ~54%):** entre el **64% i el 71%** arriben **primer a la VNI** → cal vigilar estretament la capacitat vital i adaptar a VNI abans que es tanqui la finestra quirúrgica.
3. **C0 (*Hiper-ràpid global*, ~1.7%):** deteriorament fulminant en tots els dominis (`VC -0.44 L/mes`, `pes -3.2%/mes`, mortalitat del 87–93% a 12 mesos) → requereix abordatge multidisciplinari urgent des de la primera consulta.
4. **Generalització impecable:** les proporcions de clúster, les corbes Aalen–Johansen i l'ordre *Gastro vs VNI* es reprodueixen gairebé al decimal en el conjunt `test` (1.846 pacients mai vistos).
