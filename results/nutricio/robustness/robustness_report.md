# Informe de robustesa, calibració i explicabilitat — Nutrició (MN5)

Objectius analitzats: `gastro_proc`, `deglucio2`, `pes5`.

## Resum global a `test` (6 mesos)

![Resum global tots els objectius](fig_summary_all_targets.png)

| Objectiu | Millor família (AUC 6m test) | AUC 6m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- |
| `gastro_proc` | XGBoost | 0.896 | 0.0159 | 0.0881 |
| `deglucio2` | XGBoost | 0.889 | 0.0171 | 0.1161 |
| `pes5` | XGBoost | 0.772 | 0.0202 | 0.1864 |

## gastro_proc — Gastrostomia (procediment)

### 1. Comparativa de famílies a `test`

| Família | AUC 3m | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m | Pred mitjana 6m | Obs AJ 6m | Millors hiperparàmetres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.889 | 0.887 | 0.884 | 0.0266 | 0.0925 | 0.110 | 0.109 | `{"C": 0.003, "l1_ratio": 1.0}` |
| Spline GAM | 0.884 | 0.887 | 0.886 | 0.0163 | 0.0910 | 0.105 | 0.109 | `{"C": 0.01, "n_knots": 5}` |
| Decision Tree | 0.869 | 0.867 | 0.858 | 0.0143 | 0.0954 | 0.103 | 0.109 | `{"max_depth": 8, "min_samples_leaf": 1000}` |
| HistGBM | 0.895 | 0.896 | 0.892 | 0.0135 | 0.0885 | 0.106 | 0.109 | `{"l2_regularization": 50.0, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 800}` |
| XGBoost | 0.897 | 0.896 | 0.892 | 0.0159 | 0.0881 | 0.107 | 0.109 | `{"max_depth": 5, "reg_lambda": 50.0}` |

![Calibració a test (gastro_proc)](gastro_proc/plots/fig_calibration_test.png)

### 2. Comparació amb Lizio 2026 (AF-PM, landmarks amb FVC recent a 6m)

| Model | n | Esdeveniments 6m | AUC 6m | ECE-AJ 6m | Brier 6m | Pred mitjana | Obs AJ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lizio 2026 (AF-PM) | 2061 | 176 | 0.869 | 0.0978 | 0.1087 | 0.210 | 0.112 |
| Logistic | 2061 | 176 | 0.867 | 0.0335 | 0.1038 | 0.114 | 0.112 |
| Spline GAM | 2061 | 176 | 0.866 | 0.0209 | 0.1014 | 0.109 | 0.112 |
| Decision Tree | 2061 | 176 | 0.843 | 0.0235 | 0.1098 | 0.100 | 0.112 |
| HistGBM | 2061 | 176 | 0.876 | 0.0191 | 0.0999 | 0.105 | 0.112 |
| XGBoost | 2061 | 176 | 0.876 | 0.0189 | 0.0993 | 0.107 | 0.112 |

### 3. Estabilitat de l'altiplà d'hiperparàmetres (5-fold CV)

| Grid | Configs | Millor AUC 6m | Mediana AUC | DE AUC | IQR AUC | Rang AUC | % a <=0.005 del millor | Millor ECE 6m | Mediana ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 40 | 0.8820 | 0.8779 | 0.0010 | 0.0007 | 0.0047 | 100.0% | 0.0132 | 0.0138 |
| spline_gam | 20 | 0.8809 | 0.8797 | 0.0005 | 0.0006 | 0.0018 | 100.0% | 0.0053 | 0.0067 |
| tree | 30 | 0.8583 | 0.8411 | 0.0270 | 0.0322 | 0.0808 | 13.3% | 0.0063 | 0.0071 |
| hgb_struct | 25 | 0.8859 | 0.8837 | 0.0015 | 0.0024 | 0.0049 | 100.0% | 0.0047 | 0.0099 |
| hgb_reg | 20 | 0.8861 | 0.8853 | 0.0016 | 0.0020 | 0.0049 | 100.0% | 0.0051 | 0.0079 |
| xgb | 16 | 0.8890 | 0.8882 | 0.0010 | 0.0011 | 0.0029 | 100.0% | 0.0045 | 0.0068 |

**Heatmaps 2D per família:**

- [heatmap_logistic.png](gastro_proc/plots/heatmap_logistic.png)
  ![heatmap_logistic.png](gastro_proc/plots/heatmap_logistic.png)
- [heatmap_spline_gam.png](gastro_proc/plots/heatmap_spline_gam.png)
  ![heatmap_spline_gam.png](gastro_proc/plots/heatmap_spline_gam.png)
- [heatmap_tree.png](gastro_proc/plots/heatmap_tree.png)
  ![heatmap_tree.png](gastro_proc/plots/heatmap_tree.png)
- [heatmap_hgb_struct.png](gastro_proc/plots/heatmap_hgb_struct.png)
  ![heatmap_hgb_struct.png](gastro_proc/plots/heatmap_hgb_struct.png)
- [heatmap_hgb_reg.png](gastro_proc/plots/heatmap_hgb_reg.png)
  ![heatmap_hgb_reg.png](gastro_proc/plots/heatmap_hgb_reg.png)
- [heatmap_xgb.png](gastro_proc/plots/heatmap_xgb.png)
  ![heatmap_xgb.png](gastro_proc/plots/heatmap_xgb.png)

### 4. Explicabilitat

#### Coeficients estandarditzats Logistic (Top-15, 5 folds)

![Coeficients estandarditzats Logistic (Top-15, 5 folds)](gastro_proc/plots/fig_logistic_coefs.png)

#### Efectes parcials Spline GAM (9 variables clíniques)

![Efectes parcials Spline GAM (9 variables clíniques)](gastro_proc/plots/fig_spline_partial_effects.png)

#### Importància per permutació HGB a test (Top-15)

![Importància per permutació HGB a test (Top-15)](gastro_proc/plots/fig_hgb_perm_importance.png)

- Regles clíniques de l'arbre de decisió: [`tree_rules.txt`](gastro_proc/tree_rules.txt)

### 5. Ablació de parsimònia (`35 vs 12 vs 5`)

| Split | Model | Conjunt (vars) | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- | --- |
| test | HistGBM | full (35) | 0.896 | 0.892 | 0.0135 | 0.0885 |
| test | HistGBM | clinical_core (12) | 0.891 | 0.882 | 0.0129 | 0.0897 |
| test | HistGBM | bedside_5 (5) | 0.880 | 0.873 | 0.0137 | 0.0922 |
| test | Logistic | full (35) | 0.887 | 0.884 | 0.0266 | 0.0925 |
| test | Logistic | clinical_core (12) | 0.881 | 0.873 | 0.0282 | 0.0936 |
| test | Logistic | bedside_5 (5) | 0.881 | 0.871 | 0.0320 | 0.0941 |
| test | Spline GAM | full (35) | 0.887 | 0.886 | 0.0163 | 0.0910 |
| test | Spline GAM | clinical_core (12) | 0.883 | 0.876 | 0.0147 | 0.0913 |
| test | Spline GAM | bedside_5 (5) | 0.881 | 0.873 | 0.0165 | 0.0924 |
| train_cv | HistGBM | full (35) | 0.886 | 0.883 | 0.0057 | 0.0873 |
| train_cv | HistGBM | clinical_core (12) | 0.878 | 0.872 | 0.0058 | 0.0897 |
| train_cv | HistGBM | bedside_5 (5) | 0.866 | 0.858 | 0.0039 | 0.0918 |
| train_cv | Logistic | full (35) | 0.882 | 0.880 | 0.0235 | 0.0905 |
| train_cv | Logistic | clinical_core (12) | 0.873 | 0.868 | 0.0220 | 0.0928 |
| train_cv | Logistic | bedside_5 (5) | 0.864 | 0.858 | 0.0225 | 0.0949 |
| train_cv | Spline GAM | full (35) | 0.881 | 0.876 | 0.0066 | 0.0882 |
| train_cv | Spline GAM | clinical_core (12) | 0.874 | 0.867 | 0.0090 | 0.0903 |
| train_cv | Spline GAM | bedside_5 (5) | 0.865 | 0.859 | 0.0089 | 0.0923 |

![Ablació de parsimònia (gastro_proc)](gastro_proc/plots/fig_parsimony.png)

### 6. Estabilitat multi-seed (`seeds 0..4` a `test`)

| Model | AUC 6m (mitjana ± DE) | AUC 12m (mitjana ± DE) | ECE-AJ 6m (mitjana ± DE) | Brier 6m (mitjana ± DE) |
| --- | --- | --- | --- | --- |
| HistGBM | 0.8955 ± 0.0003 | 0.8909 ± 0.0005 | 0.0129 ± 0.0015 | 0.0884 ± 0.0002 |
| XGBoost | 0.8966 ± 0.0003 | 0.8923 ± 0.0003 | 0.0151 ± 0.0003 | 0.0877 ± 0.0001 |

### 7. Sensibilitat a la censura per intervals (`mid / hi / lo` a `test`)

| Model | Mode censura | n test | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | mid | 7525 | 0.887 | 0.884 | 0.0266 | 0.0925 |
| Spline GAM | mid | 7525 | 0.887 | 0.886 | 0.0163 | 0.0910 |
| HistGBM | mid | 7525 | 0.896 | 0.892 | 0.0135 | 0.0885 |
| Logistic | hi | 7525 | 0.884 | 0.889 | 0.0194 | 0.0850 |
| Spline GAM | hi | 7525 | 0.884 | 0.890 | 0.0117 | 0.0840 |
| HistGBM | hi | 7525 | 0.893 | 0.895 | 0.0102 | 0.0814 |
| Logistic | lo | 7370 | 0.871 | 0.870 | 0.0302 | 0.0895 |
| Spline GAM | lo | 7370 | 0.874 | 0.875 | 0.0185 | 0.0881 |
| HistGBM | lo | 7370 | 0.880 | 0.880 | 0.0146 | 0.0856 |

### 8. Robustesa per subgrups a `test` (AUC 6m)

| Subgrup | n | Esdeveniments 6m | Logistic AUC 6m | Spline GAM AUC 6m | HistGBM AUC 6m |
| --- | --- | --- | --- | --- | --- |
| `inici_bulbar==1` | 1176 | 268 | 0.804 | 0.791 | 0.801 |
| `inici_bulbar==0` | 6015 | 326 | 0.887 | 0.889 | 0.901 |
| `home==1` | 4985 | 369 | 0.878 | 0.878 | 0.890 |
| `home==0` | 2540 | 270 | 0.896 | 0.896 | 0.897 |
| `escala_R==1` | 4525 | 432 | 0.861 | 0.864 | 0.873 |
| `escala_R==0` | 3000 | 207 | 0.916 | 0.911 | 0.922 |
| `fast_progressor==1` | 3631 | 473 | 0.848 | 0.851 | 0.857 |
| `fast_progressor==0` | 3631 | 119 | 0.888 | 0.885 | 0.908 |
| `primer_landmark==1` | 1843 | 140 | 0.868 | 0.866 | 0.878 |
| `primer_landmark==0` | 5682 | 499 | 0.893 | 0.895 | 0.901 |

![Subgrups a test (gastro_proc)](gastro_proc/plots/fig_subgroups_test.png)

## deglucio2 — Deglució <= 2 (necessitat)

### 1. Comparativa de famílies a `test`

| Família | AUC 3m | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m | Pred mitjana 6m | Obs AJ 6m | Millors hiperparàmetres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.885 | 0.882 | 0.883 | 0.0427 | 0.1238 | 0.175 | 0.184 | `{"C": 0.003, "l1_ratio": 0.5}` |
| Spline GAM | 0.886 | 0.885 | 0.884 | 0.0297 | 0.1197 | 0.169 | 0.184 | `{"C": 0.01, "n_knots": 4}` |
| Decision Tree | 0.860 | 0.859 | 0.855 | 0.0134 | 0.1283 | 0.172 | 0.184 | `{"max_depth": 8, "min_samples_leaf": 500}` |
| HistGBM | 0.891 | 0.888 | 0.885 | 0.0188 | 0.1168 | 0.173 | 0.184 | `{"l2_regularization": 50.0, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 800}` |
| XGBoost | 0.892 | 0.889 | 0.889 | 0.0171 | 0.1161 | 0.173 | 0.184 | `{"max_depth": 5, "reg_lambda": 2.0}` |

![Calibració a test (deglucio2)](deglucio2/plots/fig_calibration_test.png)

### 3. Estabilitat de l'altiplà d'hiperparàmetres (5-fold CV)

| Grid | Configs | Millor AUC 6m | Mediana AUC | DE AUC | IQR AUC | Rang AUC | % a <=0.005 del millor | Millor ECE 6m | Mediana ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 40 | 0.8695 | 0.8674 | 0.0008 | 0.0012 | 0.0024 | 100.0% | 0.0218 | 0.0223 |
| spline_gam | 20 | 0.8711 | 0.8700 | 0.0007 | 0.0010 | 0.0024 | 100.0% | 0.0137 | 0.0146 |
| tree | 30 | 0.8485 | 0.8334 | 0.0131 | 0.0232 | 0.0398 | 10.0% | 0.0064 | 0.0115 |
| hgb_struct | 25 | 0.8761 | 0.8744 | 0.0011 | 0.0017 | 0.0040 | 100.0% | 0.0089 | 0.0123 |
| hgb_reg | 20 | 0.8764 | 0.8747 | 0.0021 | 0.0028 | 0.0067 | 85.0% | 0.0101 | 0.0120 |
| xgb | 16 | 0.8789 | 0.8772 | 0.0020 | 0.0022 | 0.0054 | 75.0% | 0.0079 | 0.0094 |

**Heatmaps 2D per família:**

- [heatmap_logistic.png](deglucio2/plots/heatmap_logistic.png)
  ![heatmap_logistic.png](deglucio2/plots/heatmap_logistic.png)
- [heatmap_spline_gam.png](deglucio2/plots/heatmap_spline_gam.png)
  ![heatmap_spline_gam.png](deglucio2/plots/heatmap_spline_gam.png)
- [heatmap_tree.png](deglucio2/plots/heatmap_tree.png)
  ![heatmap_tree.png](deglucio2/plots/heatmap_tree.png)
- [heatmap_hgb_struct.png](deglucio2/plots/heatmap_hgb_struct.png)
  ![heatmap_hgb_struct.png](deglucio2/plots/heatmap_hgb_struct.png)
- [heatmap_hgb_reg.png](deglucio2/plots/heatmap_hgb_reg.png)
  ![heatmap_hgb_reg.png](deglucio2/plots/heatmap_hgb_reg.png)
- [heatmap_xgb.png](deglucio2/plots/heatmap_xgb.png)
  ![heatmap_xgb.png](deglucio2/plots/heatmap_xgb.png)

### 4. Explicabilitat

#### Coeficients estandarditzats Logistic (Top-15, 5 folds)

![Coeficients estandarditzats Logistic (Top-15, 5 folds)](deglucio2/plots/fig_logistic_coefs.png)

#### Efectes parcials Spline GAM (9 variables clíniques)

![Efectes parcials Spline GAM (9 variables clíniques)](deglucio2/plots/fig_spline_partial_effects.png)

#### Importància per permutació HGB a test (Top-15)

![Importància per permutació HGB a test (Top-15)](deglucio2/plots/fig_hgb_perm_importance.png)

- Regles clíniques de l'arbre de decisió: [`tree_rules.txt`](deglucio2/tree_rules.txt)

### 5. Ablació de parsimònia (`35 vs 12 vs 5`)

| Split | Model | Conjunt (vars) | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- | --- |
| test | HistGBM | full (35) | 0.888 | 0.885 | 0.0188 | 0.1168 |
| test | HistGBM | clinical_core (12) | 0.882 | 0.878 | 0.0197 | 0.1194 |
| test | HistGBM | bedside_5 (5) | 0.859 | 0.850 | 0.0201 | 0.1280 |
| test | Logistic | full (35) | 0.882 | 0.883 | 0.0427 | 0.1238 |
| test | Logistic | clinical_core (12) | 0.877 | 0.877 | 0.0448 | 0.1263 |
| test | Logistic | bedside_5 (5) | 0.858 | 0.852 | 0.0436 | 0.1329 |
| test | Spline GAM | full (35) | 0.885 | 0.884 | 0.0297 | 0.1197 |
| test | Spline GAM | clinical_core (12) | 0.880 | 0.876 | 0.0343 | 0.1215 |
| test | Spline GAM | bedside_5 (5) | 0.861 | 0.853 | 0.0297 | 0.1292 |
| train_cv | HistGBM | full (35) | 0.876 | 0.879 | 0.0102 | 0.1192 |
| train_cv | HistGBM | clinical_core (12) | 0.870 | 0.869 | 0.0100 | 0.1216 |
| train_cv | HistGBM | bedside_5 (5) | 0.846 | 0.839 | 0.0078 | 0.1299 |
| train_cv | Logistic | full (35) | 0.869 | 0.871 | 0.0298 | 0.1247 |
| train_cv | Logistic | clinical_core (12) | 0.865 | 0.866 | 0.0311 | 0.1261 |
| train_cv | Logistic | bedside_5 (5) | 0.847 | 0.843 | 0.0310 | 0.1327 |
| train_cv | Spline GAM | full (35) | 0.871 | 0.872 | 0.0170 | 0.1220 |
| train_cv | Spline GAM | clinical_core (12) | 0.866 | 0.863 | 0.0162 | 0.1236 |
| train_cv | Spline GAM | bedside_5 (5) | 0.848 | 0.843 | 0.0163 | 0.1300 |

![Ablació de parsimònia (deglucio2)](deglucio2/plots/fig_parsimony.png)

### 6. Estabilitat multi-seed (`seeds 0..4` a `test`)

| Model | AUC 6m (mitjana ± DE) | AUC 12m (mitjana ± DE) | ECE-AJ 6m (mitjana ± DE) | Brier 6m (mitjana ± DE) |
| --- | --- | --- | --- | --- |
| HistGBM | 0.8881 ± 0.0011 | 0.8865 ± 0.0010 | 0.0195 ± 0.0016 | 0.1165 ± 0.0005 |
| XGBoost | 0.8895 ± 0.0005 | 0.8895 ± 0.0002 | 0.0181 ± 0.0012 | 0.1160 ± 0.0003 |

### 7. Sensibilitat a la censura per intervals (`mid / hi / lo` a `test`)

| Model | Mode censura | n test | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | mid | 6331 | 0.882 | 0.883 | 0.0427 | 0.1238 |
| Spline GAM | mid | 6331 | 0.885 | 0.884 | 0.0297 | 0.1197 |
| HistGBM | mid | 6331 | 0.888 | 0.885 | 0.0188 | 0.1168 |
| Logistic | hi | 6331 | 0.883 | 0.887 | 0.0367 | 0.1138 |
| Spline GAM | hi | 6331 | 0.885 | 0.888 | 0.0227 | 0.1104 |
| HistGBM | hi | 6331 | 0.889 | 0.888 | 0.0126 | 0.1081 |
| Logistic | lo | 6063 | 0.868 | 0.866 | 0.0312 | 0.1184 |
| Spline GAM | lo | 6063 | 0.872 | 0.869 | 0.0207 | 0.1144 |
| HistGBM | lo | 6063 | 0.876 | 0.871 | 0.0109 | 0.1112 |

### 8. Robustesa per subgrups a `test` (AUC 6m)

| Subgrup | n | Esdeveniments 6m | Logistic AUC 6m | Spline GAM AUC 6m | HistGBM AUC 6m |
| --- | --- | --- | --- | --- | --- |
| `inici_bulbar==1` | 656 | 246 | 0.763 | 0.762 | 0.775 |
| `inici_bulbar==0` | 5424 | 629 | 0.885 | 0.891 | 0.892 |
| `home==1` | 4286 | 590 | 0.874 | 0.875 | 0.880 |
| `home==0` | 2045 | 344 | 0.894 | 0.900 | 0.899 |
| `escala_R==1` | 3789 | 630 | 0.859 | 0.863 | 0.869 |
| `escala_R==0` | 2542 | 304 | 0.904 | 0.906 | 0.905 |
| `fast_progressor==1` | 3063 | 672 | 0.841 | 0.850 | 0.854 |
| `fast_progressor==0` | 3063 | 205 | 0.877 | 0.882 | 0.879 |
| `primer_landmark==1` | 1687 | 308 | 0.872 | 0.879 | 0.881 |
| `primer_landmark==0` | 4644 | 626 | 0.890 | 0.891 | 0.892 |

![Subgrups a test (deglucio2)](deglucio2/plots/fig_subgroups_test.png)

## pes5 — Pèrdua de pes >= 5% (necessitat)

### 1. Comparativa de famílies a `test`

| Família | AUC 3m | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m | Pred mitjana 6m | Obs AJ 6m | Millors hiperparàmetres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.782 | 0.757 | 0.734 | 0.0416 | 0.1979 | 0.272 | 0.299 | `{"C": 0.003, "l1_ratio": 1.0}` |
| Spline GAM | 0.783 | 0.755 | 0.731 | 0.0236 | 0.1919 | 0.278 | 0.299 | `{"C": 5.0, "n_knots": 3}` |
| Decision Tree | 0.769 | 0.746 | 0.724 | 0.0320 | 0.1992 | 0.270 | 0.299 | `{"max_depth": 8, "min_samples_leaf": 2000}` |
| HistGBM | 0.798 | 0.768 | 0.750 | 0.0180 | 0.1879 | 0.280 | 0.299 | `{"l2_regularization": 50.0, "learning_rate": 0.02, "max_depth": 4, "min_samples_leaf": 800}` |
| XGBoost | 0.802 | 0.772 | 0.754 | 0.0202 | 0.1864 | 0.278 | 0.299 | `{"max_depth": 5, "reg_lambda": 10.0}` |

![Calibració a test (pes5)](pes5/plots/fig_calibration_test.png)

### 3. Estabilitat de l'altiplà d'hiperparàmetres (5-fold CV)

| Grid | Configs | Millor AUC 6m | Mediana AUC | DE AUC | IQR AUC | Rang AUC | % a <=0.005 del millor | Millor ECE 6m | Mediana ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 40 | 0.7688 | 0.7591 | 0.0025 | 0.0006 | 0.0103 | 7.5% | 0.0183 | 0.0194 |
| spline_gam | 20 | 0.7657 | 0.7646 | 0.0005 | 0.0006 | 0.0016 | 100.0% | 0.0140 | 0.0160 |
| tree | 30 | 0.7525 | 0.7394 | 0.0207 | 0.0182 | 0.0617 | 30.0% | 0.0160 | 0.0212 |
| hgb_struct | 25 | 0.7753 | 0.7733 | 0.0011 | 0.0018 | 0.0040 | 100.0% | 0.0125 | 0.0164 |
| hgb_reg | 20 | 0.7778 | 0.7739 | 0.0035 | 0.0053 | 0.0115 | 55.0% | 0.0118 | 0.0157 |
| xgb | 16 | 0.7801 | 0.7783 | 0.0024 | 0.0028 | 0.0063 | 75.0% | 0.0109 | 0.0155 |

**Heatmaps 2D per família:**

- [heatmap_logistic.png](pes5/plots/heatmap_logistic.png)
  ![heatmap_logistic.png](pes5/plots/heatmap_logistic.png)
- [heatmap_spline_gam.png](pes5/plots/heatmap_spline_gam.png)
  ![heatmap_spline_gam.png](pes5/plots/heatmap_spline_gam.png)
- [heatmap_tree.png](pes5/plots/heatmap_tree.png)
  ![heatmap_tree.png](pes5/plots/heatmap_tree.png)
- [heatmap_hgb_struct.png](pes5/plots/heatmap_hgb_struct.png)
  ![heatmap_hgb_struct.png](pes5/plots/heatmap_hgb_struct.png)
- [heatmap_hgb_reg.png](pes5/plots/heatmap_hgb_reg.png)
  ![heatmap_hgb_reg.png](pes5/plots/heatmap_hgb_reg.png)
- [heatmap_xgb.png](pes5/plots/heatmap_xgb.png)
  ![heatmap_xgb.png](pes5/plots/heatmap_xgb.png)

### 4. Explicabilitat

#### Coeficients estandarditzats Logistic (Top-15, 5 folds)

![Coeficients estandarditzats Logistic (Top-15, 5 folds)](pes5/plots/fig_logistic_coefs.png)

#### Efectes parcials Spline GAM (9 variables clíniques)

![Efectes parcials Spline GAM (9 variables clíniques)](pes5/plots/fig_spline_partial_effects.png)

#### Importància per permutació HGB a test (Top-15)

![Importància per permutació HGB a test (Top-15)](pes5/plots/fig_hgb_perm_importance.png)

- Regles clíniques de l'arbre de decisió: [`tree_rules.txt`](pes5/tree_rules.txt)

### 5. Ablació de parsimònia (`35 vs 12 vs 5`)

| Split | Model | Conjunt (vars) | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- | --- |
| test | HistGBM | full (35) | 0.768 | 0.750 | 0.0180 | 0.1879 |
| test | HistGBM | clinical_core (12) | 0.758 | 0.742 | 0.0163 | 0.1922 |
| test | HistGBM | bedside_5 (5) | 0.751 | 0.739 | 0.0135 | 0.1947 |
| test | Logistic | full (35) | 0.757 | 0.734 | 0.0416 | 0.1979 |
| test | Logistic | clinical_core (12) | 0.749 | 0.734 | 0.0389 | 0.1993 |
| test | Logistic | bedside_5 (5) | 0.750 | 0.741 | 0.0388 | 0.2010 |
| test | Spline GAM | full (35) | 0.755 | 0.731 | 0.0236 | 0.1919 |
| test | Spline GAM | clinical_core (12) | 0.751 | 0.732 | 0.0211 | 0.1936 |
| test | Spline GAM | bedside_5 (5) | 0.751 | 0.737 | 0.0279 | 0.1940 |
| train_cv | HistGBM | full (35) | 0.778 | 0.759 | 0.0142 | 0.1855 |
| train_cv | HistGBM | clinical_core (12) | 0.769 | 0.753 | 0.0119 | 0.1885 |
| train_cv | HistGBM | bedside_5 (5) | 0.758 | 0.746 | 0.0108 | 0.1923 |
| train_cv | Logistic | full (35) | 0.769 | 0.749 | 0.0503 | 0.1974 |
| train_cv | Logistic | clinical_core (12) | 0.761 | 0.746 | 0.0445 | 0.1991 |
| train_cv | Logistic | bedside_5 (5) | 0.756 | 0.747 | 0.0482 | 0.2017 |
| train_cv | Spline GAM | full (35) | 0.766 | 0.747 | 0.0154 | 0.1884 |
| train_cv | Spline GAM | clinical_core (12) | 0.764 | 0.742 | 0.0149 | 0.1896 |
| train_cv | Spline GAM | bedside_5 (5) | 0.757 | 0.745 | 0.0183 | 0.1924 |

![Ablació de parsimònia (pes5)](pes5/plots/fig_parsimony.png)

### 6. Estabilitat multi-seed (`seeds 0..4` a `test`)

| Model | AUC 6m (mitjana ± DE) | AUC 12m (mitjana ± DE) | ECE-AJ 6m (mitjana ± DE) | Brier 6m (mitjana ± DE) |
| --- | --- | --- | --- | --- |
| HistGBM | 0.7670 ± 0.0009 | 0.7507 ± 0.0015 | 0.0163 ± 0.0043 | 0.1886 ± 0.0003 |
| XGBoost | 0.7714 ± 0.0011 | 0.7553 ± 0.0018 | 0.0192 ± 0.0014 | 0.1867 ± 0.0003 |

### 7. Sensibilitat a la censura per intervals (`mid / hi / lo` a `test`)

| Model | Mode censura | n test | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | mid | 5647 | 0.757 | 0.734 | 0.0416 | 0.1979 |
| Spline GAM | mid | 5647 | 0.755 | 0.731 | 0.0236 | 0.1919 |
| HistGBM | mid | 5647 | 0.768 | 0.750 | 0.0180 | 0.1879 |
| Logistic | hi | 5647 | 0.767 | 0.731 | 0.0411 | 0.1757 |
| Spline GAM | hi | 5647 | 0.764 | 0.729 | 0.0379 | 0.1725 |
| HistGBM | hi | 5647 | 0.778 | 0.745 | 0.0365 | 0.1681 |
| Logistic | lo | 5265 | 0.720 | 0.698 | 0.0363 | 0.2013 |
| Spline GAM | lo | 5265 | 0.731 | 0.700 | 0.0262 | 0.1952 |
| HistGBM | lo | 5265 | 0.739 | 0.720 | 0.0190 | 0.1920 |

### 8. Robustesa per subgrups a `test` (AUC 6m)

| Subgrup | n | Esdeveniments 6m | Logistic AUC 6m | Spline GAM AUC 6m | HistGBM AUC 6m |
| --- | --- | --- | --- | --- | --- |
| `inici_bulbar==1` | 917 | 317 | 0.720 | 0.702 | 0.720 |
| `inici_bulbar==0` | 4440 | 914 | 0.762 | 0.764 | 0.774 |
| `home==1` | 3673 | 836 | 0.762 | 0.762 | 0.775 |
| `home==0` | 1974 | 466 | 0.746 | 0.740 | 0.752 |
| `escala_R==1` | 3234 | 642 | 0.736 | 0.728 | 0.744 |
| `escala_R==0` | 2413 | 660 | 0.776 | 0.778 | 0.790 |
| `fast_progressor==1` | 2675 | 720 | 0.723 | 0.719 | 0.734 |
| `fast_progressor==0` | 2677 | 500 | 0.770 | 0.771 | 0.782 |
| `primer_landmark==1` | 1663 | 474 | 0.688 | 0.685 | 0.710 |
| `primer_landmark==0` | 3984 | 828 | 0.798 | 0.796 | 0.807 |

![Subgrups a test (pes5)](pes5/plots/fig_subgroups_test.png)
