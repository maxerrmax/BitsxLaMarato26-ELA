# Informe Benchmark CV (5-fold CV estrictament sobre `train`)

Objectius detectats: `gastro_proc`, `deglucio2`, `pes5`, `vni_proc`, `vc50`, `joint_proc`, `joint_nec`.

> **Nota metodològica:** Totes les mètriques, selecció d'hiperparàmetres, calibració i explicabilitat provenen exclusivament dels 5 folds de `data_proc/train/` (no s'ha tocat `test`).

## Resums globals en 5-fold CV

![fig_summary_menjar_cv.png](fig_summary_menjar_cv.png)

![fig_summary_respirar_cv.png](fig_summary_respirar_cv.png)

![fig_summary_joint_cv.png](fig_summary_joint_cv.png)

### Millor família per objectiu individual (AUC 6m CV)

| Objectiu | Millor família | AUC 6m | DE fold | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- |
| `gastro_proc` | XGBoost | 0.892 | 0.006 | 0.0051 | 0.0857 |
| `deglucio2` | XGBoost | 0.880 | 0.006 | 0.0068 | 0.1170 |
| `pes5` | XGBoost | 0.785 | 0.010 | 0.0126 | 0.1819 |
| `vni_proc` | XGBoost | 0.850 | 0.008 | 0.0114 | 0.1028 |
| `vc50` | XGBoost | 0.885 | 0.005 | 0.0112 | 0.1218 |

### Resum models conjunts (millor família per causa, 6m CV)

| Objectiu conjunt | Causa | Millor família | AUC 6m | ECE-AJ 6m | AUC Resp.<Nutr. 12m |
| --- | --- | --- | --- | --- | --- |
| `joint_proc` | Nutrició | XGBoost | 0.896 | 0.0057 | 0.853 |
| `joint_proc` | Respiració | XGBoost | 0.852 | 0.0081 | 0.853 |
| `joint_proc` | Mort | XGBoost | 0.914 | 0.0096 | 0.853 |
| `joint_nec` | Nutrició | XGBoost | 0.876 | 0.0068 | 0.832 |
| `joint_nec` | Respiració | XGBoost | 0.891 | 0.0084 | 0.832 |
| `joint_nec` | Mort | XGBoost | 0.903 | 0.0065 | 0.832 |

## gastro_proc — Gastrostomia (procediment)

### 1. Comparativa de famílies (5-fold CV sobre `train`)

| Família | AUC 3m | AUC 6m (± DE fold) | AUC 12m | ECE-AJ 6m | Brier 6m | Pred mitjana 6m | Obs AJ 6m | Millors hiperparàmetres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.891 | 0.885 ± 0.006 | 0.882 | 0.0205 | 0.0894 | 0.111 | 0.107 | `{"C": 0.003, "l1_ratio": 0.75}` |
| Spline GAM | 0.886 | 0.882 ± 0.007 | 0.877 | 0.0087 | 0.0878 | 0.107 | 0.107 | `{"C": 0.05, "n_knots": 3}` |
| Decision Tree | 0.859 | 0.855 ± 0.005 | 0.851 | 0.0074 | 0.0951 | 0.104 | 0.107 | `{"max_depth": 8, "min_samples_leaf": 1000}` |
| HistGBM | 0.894 | 0.890 ± 0.007 | 0.887 | 0.0053 | 0.0862 | 0.108 | 0.107 | `{"l2_regularization": 50.0, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 200}` |
| HistGBM Mono | 0.893 | 0.887 ± 0.006 | 0.885 | 0.0053 | 0.0866 | 0.109 | 0.107 | `{"l2_regularization": 10.0, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 500}` |
| XGBoost | 0.897 | 0.892 ± 0.006 | 0.889 | 0.0051 | 0.0857 | 0.108 | 0.107 | `{"max_depth": 4, "reg_lambda": 0.5}` |

![Calibració OOF (gastro_proc)](gastro_proc/plots/fig_calibration_cv.png)

#### Comparació amb Lizio 2026 (AF-PM, landmarks amb FVC recent a 6m)

| Model | n | Esdeveniments 6m | AUC 6m | ECE-AJ 6m | Brier 6m | Pred mitjana | Obs AJ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Lizio 2026 (AF-PM) | 7802 | 642 | 0.856 | 0.0897 | 0.0976 | 0.200 | 0.109 |
| Logistic | 7802 | 642 | 0.864 | 0.0196 | 0.0965 | 0.105 | 0.109 |
| Spline GAM | 7802 | 642 | 0.858 | 0.0081 | 0.0943 | 0.104 | 0.109 |
| Decision Tree | 7802 | 642 | 0.836 | 0.0140 | 0.1025 | 0.098 | 0.109 |
| HistGBM | 7802 | 642 | 0.873 | 0.0073 | 0.0922 | 0.105 | 0.109 |
| HistGBM Mono | 7802 | 642 | 0.869 | 0.0059 | 0.0934 | 0.107 | 0.109 |
| XGBoost | 7802 | 642 | 0.875 | 0.0083 | 0.0926 | 0.105 | 0.109 |

### 2. Estabilitat de l'altiplà d'hiperparàmetres (5-fold CV)

| Grid | Configs | Millor AUC 6m | Mediana AUC | DE AUC | IQR AUC | Rang AUC | % <=0.005 del millor | Millor ECE 6m | Mediana ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 35 | 0.8858 | 0.8822 | 0.0011 | 0.0012 | 0.0048 | 100.0% | 0.0129 | 0.0134 |
| spline_gam | 20 | 0.8829 | 0.8813 | 0.0010 | 0.0010 | 0.0039 | 100.0% | 0.0083 | 0.0096 |
| tree | 30 | 0.8554 | 0.8402 | 0.0206 | 0.0249 | 0.0624 | 13.3% | 0.0050 | 0.0079 |
| hgb_struct | 25 | 0.8884 | 0.8874 | 0.0005 | 0.0007 | 0.0019 | 100.0% | 0.0057 | 0.0087 |
| hgb_reg | 20 | 0.8902 | 0.8872 | 0.0030 | 0.0044 | 0.0089 | 70.0% | 0.0053 | 0.0087 |
| hgb_mono | 2 | 0.8882 | 0.8879 | 0.0005 | 0.0004 | 0.0008 | 100.0% | 0.0053 | 0.0055 |
| xgb | 16 | 0.8928 | 0.8914 | 0.0014 | 0.0020 | 0.0041 | 100.0% | 0.0051 | 0.0075 |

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

### 3. Explicabilitat (CV / train)

#### Coeficients estandarditzats Logistic (Top-15, 5 folds)

![Coeficients estandarditzats Logistic (Top-15, 5 folds)](gastro_proc/plots/fig_logistic_coefs.png)

#### Efectes parcials Spline GAM

![Efectes parcials Spline GAM](gastro_proc/plots/fig_spline_partial_effects.png)

#### Importància per permutació HGB (Top-15, fold 0 val)

![Importància per permutació HGB (Top-15, fold 0 val)](gastro_proc/plots/fig_hgb_perm_importance.png)

- Regles clíniques de l'arbre de decisió: [`tree_rules.txt`](gastro_proc/tree_rules.txt)

### 4. Ablació de parsimònia (5-fold CV)

| Model | Conjunt (vars) | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- |
| HistGBM | v5_full (61) | 0.890 | 0.887 | 0.0053 | 0.0862 |
| HistGBM | clinical_core_menjar (12) | 0.878 | 0.871 | 0.0054 | 0.0898 |
| HistGBM | bedside_5_menjar (5) | 0.868 | 0.857 | 0.0037 | 0.0920 |
| Logistic | v5_full (61) | 0.885 | 0.882 | 0.0205 | 0.0894 |
| Logistic | clinical_core_menjar (12) | 0.876 | 0.871 | 0.0208 | 0.0921 |
| Logistic | bedside_5_menjar (5) | 0.868 | 0.862 | 0.0210 | 0.0940 |
| Spline GAM | v5_full (61) | 0.882 | 0.877 | 0.0087 | 0.0878 |
| Spline GAM | clinical_core_menjar (12) | 0.875 | 0.866 | 0.0086 | 0.0905 |
| Spline GAM | bedside_5_menjar (5) | 0.866 | 0.857 | 0.0081 | 0.0926 |

![Ablació de parsimònia (gastro_proc)](gastro_proc/plots/fig_parsimony_cv.png)

### 5. Estabilitat multi-seed (`seeds 0..4` en 5-fold CV)

| Model | AUC 6m (mitjana ± DE) | AUC 12m (mitjana ± DE) | ECE-AJ 6m (mitjana ± DE) | Brier 6m (mitjana ± DE) |
| --- | --- | --- | --- | --- |
| HistGBM | 0.8891 ± 0.0005 | 0.8867 ± 0.0005 | 0.0055 ± 0.0007 | 0.0863 ± 0.0001 |
| HistGBM Mono | 0.8878 ± 0.0006 | 0.8848 ± 0.0007 | 0.0062 ± 0.0008 | 0.0865 ± 0.0000 |
| XGBoost | 0.8922 ± 0.0002 | 0.8895 ± 0.0002 | 0.0058 ± 0.0003 | 0.0858 ± 0.0001 |

### 6. Sensibilitat a la censura per intervals (`mid / hi / lo` en 5-fold CV)

| Model | Mode censura | n landmarks | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | mid | 30091 | 0.885 | 0.882 | 0.0205 | 0.0894 |
| Spline GAM | mid | 30091 | 0.882 | 0.877 | 0.0087 | 0.0878 |
| HistGBM | mid | 30091 | 0.890 | 0.887 | 0.0053 | 0.0862 |
| Logistic | hi | 30091 | 0.888 | 0.886 | 0.0186 | 0.0811 |
| Spline GAM | hi | 30091 | 0.888 | 0.884 | 0.0092 | 0.0797 |
| HistGBM | hi | 30091 | 0.894 | 0.892 | 0.0061 | 0.0784 |
| Logistic | lo | 29455 | 0.863 | 0.861 | 0.0224 | 0.0895 |
| Spline GAM | lo | 29455 | 0.860 | 0.857 | 0.0083 | 0.0877 |
| HistGBM | lo | 29455 | 0.869 | 0.870 | 0.0051 | 0.0859 |

### 7. Robustesa per subgrups OOF (AUC 6m)

| Subgrup | n | Esdev. 6m | Logistic AUC 6m | Spline GAM AUC 6m | HistGBM AUC 6m | HistGBM Mono AUC 6m |
| --- | --- | --- | --- | --- | --- | --- |
| `inici_bulbar==1` | 4834 | 1094 | 0.802 | 0.793 | 0.807 | 0.803 |
| `inici_bulbar==0` | 23912 | 1282 | 0.879 | 0.877 | 0.887 | 0.885 |
| `home==1` | 19293 | 1354 | 0.886 | 0.884 | 0.892 | 0.890 |
| `home==0` | 10798 | 1183 | 0.877 | 0.873 | 0.881 | 0.879 |
| `escala_R==1` | 18170 | 1741 | 0.877 | 0.872 | 0.881 | 0.880 |
| `escala_R==0` | 11921 | 796 | 0.890 | 0.889 | 0.896 | 0.892 |
| `fast_progressor==1` | 14426 | 1826 | 0.847 | 0.845 | 0.852 | 0.850 |
| `fast_progressor==0` | 14431 | 535 | 0.893 | 0.888 | 0.900 | 0.896 |
| `primer_landmark==1` | 7382 | 645 | 0.870 | 0.865 | 0.873 | 0.871 |
| `primer_landmark==0` | 22709 | 1892 | 0.889 | 0.888 | 0.895 | 0.893 |

![Subgrups OOF (gastro_proc)](gastro_proc/plots/fig_subgroups_cv.png)

## deglucio2 — Deglució <= 2 (necessitat)

### 1. Comparativa de famílies (5-fold CV sobre `train`)

| Família | AUC 3m | AUC 6m (± DE fold) | AUC 12m | ECE-AJ 6m | Brier 6m | Pred mitjana 6m | Obs AJ 6m | Millors hiperparàmetres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.873 | 0.872 ± 0.007 | 0.874 | 0.0233 | 0.1221 | 0.181 | 0.183 | `{"C": 0.01, "l1_ratio": 0.75}` |
| Spline GAM | 0.871 | 0.873 ± 0.006 | 0.875 | 0.0168 | 0.1210 | 0.177 | 0.183 | `{"C": 0.01, "n_knots": 5}` |
| Decision Tree | 0.849 | 0.850 ± 0.007 | 0.850 | 0.0113 | 0.1298 | 0.177 | 0.183 | `{"max_depth": 8, "min_samples_leaf": 1000}` |
| HistGBM | 0.877 | 0.877 ± 0.007 | 0.880 | 0.0101 | 0.1190 | 0.181 | 0.183 | `{"l2_regularization": 1.0, "learning_rate": 0.05, "max_depth": 2, "min_samples_leaf": 800}` |
| HistGBM Mono | 0.876 | 0.876 ± 0.007 | 0.878 | 0.0076 | 0.1186 | 0.183 | 0.183 | `{"l2_regularization": 50.0, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 200}` |
| XGBoost | 0.880 | 0.880 ± 0.006 | 0.883 | 0.0068 | 0.1170 | 0.183 | 0.183 | `{"max_depth": 5, "reg_lambda": 0.5}` |

![Calibració OOF (deglucio2)](deglucio2/plots/fig_calibration_cv.png)

### 2. Estabilitat de l'altiplà d'hiperparàmetres (5-fold CV)

| Grid | Configs | Millor AUC 6m | Mediana AUC | DE AUC | IQR AUC | Rang AUC | % <=0.005 del millor | Millor ECE 6m | Mediana ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 35 | 0.8731 | 0.8707 | 0.0010 | 0.0014 | 0.0033 | 100.0% | 0.0233 | 0.0240 |
| spline_gam | 20 | 0.8730 | 0.8717 | 0.0009 | 0.0009 | 0.0031 | 100.0% | 0.0159 | 0.0169 |
| tree | 30 | 0.8502 | 0.8351 | 0.0142 | 0.0216 | 0.0436 | 13.3% | 0.0101 | 0.0116 |
| hgb_struct | 25 | 0.8770 | 0.8763 | 0.0005 | 0.0007 | 0.0022 | 100.0% | 0.0093 | 0.0109 |
| hgb_reg | 20 | 0.8779 | 0.8762 | 0.0024 | 0.0033 | 0.0083 | 80.0% | 0.0092 | 0.0115 |
| hgb_mono | 2 | 0.8762 | 0.8758 | 0.0005 | 0.0004 | 0.0007 | 100.0% | 0.0076 | 0.0080 |
| xgb | 16 | 0.8807 | 0.8792 | 0.0017 | 0.0025 | 0.0044 | 100.0% | 0.0068 | 0.0093 |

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

### 3. Explicabilitat (CV / train)

#### Coeficients estandarditzats Logistic (Top-15, 5 folds)

![Coeficients estandarditzats Logistic (Top-15, 5 folds)](deglucio2/plots/fig_logistic_coefs.png)

#### Efectes parcials Spline GAM

![Efectes parcials Spline GAM](deglucio2/plots/fig_spline_partial_effects.png)

#### Importància per permutació HGB (Top-15, fold 0 val)

![Importància per permutació HGB (Top-15, fold 0 val)](deglucio2/plots/fig_hgb_perm_importance.png)

- Regles clíniques de l'arbre de decisió: [`tree_rules.txt`](deglucio2/tree_rules.txt)

### 4. Ablació de parsimònia (5-fold CV)

| Model | Conjunt (vars) | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- |
| HistGBM | v5_full (61) | 0.877 | 0.880 | 0.0101 | 0.1190 |
| HistGBM | clinical_core_menjar (12) | 0.872 | 0.872 | 0.0124 | 0.1217 |
| HistGBM | bedside_5_menjar (5) | 0.850 | 0.842 | 0.0094 | 0.1293 |
| Logistic | v5_full (61) | 0.872 | 0.874 | 0.0233 | 0.1221 |
| Logistic | clinical_core_menjar (12) | 0.866 | 0.867 | 0.0256 | 0.1251 |
| Logistic | bedside_5_menjar (5) | 0.849 | 0.842 | 0.0272 | 0.1323 |
| Spline GAM | v5_full (61) | 0.873 | 0.875 | 0.0168 | 0.1210 |
| Spline GAM | clinical_core_menjar (12) | 0.867 | 0.865 | 0.0171 | 0.1236 |
| Spline GAM | bedside_5_menjar (5) | 0.849 | 0.842 | 0.0158 | 0.1302 |

![Ablació de parsimònia (deglucio2)](deglucio2/plots/fig_parsimony_cv.png)

### 5. Estabilitat multi-seed (`seeds 0..4` en 5-fold CV)

| Model | AUC 6m (mitjana ± DE) | AUC 12m (mitjana ± DE) | ECE-AJ 6m (mitjana ± DE) | Brier 6m (mitjana ± DE) |
| --- | --- | --- | --- | --- |
| HistGBM | 0.8769 ± 0.0003 | 0.8795 ± 0.0003 | 0.0109 ± 0.0005 | 0.1191 ± 0.0002 |
| HistGBM Mono | 0.8759 ± 0.0004 | 0.8780 ± 0.0007 | 0.0087 ± 0.0004 | 0.1191 ± 0.0002 |
| XGBoost | 0.8803 ± 0.0002 | 0.8837 ± 0.0002 | 0.0071 ± 0.0007 | 0.1171 ± 0.0001 |

### 6. Sensibilitat a la censura per intervals (`mid / hi / lo` en 5-fold CV)

| Model | Mode censura | n landmarks | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | mid | 25361 | 0.872 | 0.874 | 0.0233 | 0.1221 |
| Spline GAM | mid | 25361 | 0.873 | 0.875 | 0.0168 | 0.1210 |
| HistGBM | mid | 25361 | 0.877 | 0.880 | 0.0101 | 0.1190 |
| Logistic | hi | 25361 | 0.873 | 0.875 | 0.0261 | 0.1151 |
| Spline GAM | hi | 25361 | 0.873 | 0.877 | 0.0175 | 0.1139 |
| HistGBM | hi | 25361 | 0.877 | 0.879 | 0.0136 | 0.1127 |
| Logistic | lo | 24311 | 0.850 | 0.850 | 0.0233 | 0.1225 |
| Spline GAM | lo | 24311 | 0.851 | 0.852 | 0.0169 | 0.1209 |
| HistGBM | lo | 24311 | 0.857 | 0.861 | 0.0119 | 0.1187 |

### 7. Robustesa per subgrups OOF (AUC 6m)

| Subgrup | n | Esdev. 6m | Logistic AUC 6m | Spline GAM AUC 6m | HistGBM AUC 6m | HistGBM Mono AUC 6m |
| --- | --- | --- | --- | --- | --- | --- |
| `inici_bulbar==1` | 2720 | 1013 | 0.749 | 0.751 | 0.761 | 0.761 |
| `inici_bulbar==0` | 21660 | 2520 | 0.874 | 0.873 | 0.878 | 0.877 |
| `home==1` | 16803 | 2223 | 0.875 | 0.876 | 0.879 | 0.878 |
| `home==0` | 8558 | 1511 | 0.865 | 0.863 | 0.870 | 0.869 |
| `escala_R==1` | 15246 | 2411 | 0.866 | 0.865 | 0.870 | 0.870 |
| `escala_R==0` | 10115 | 1323 | 0.878 | 0.878 | 0.882 | 0.881 |
| `fast_progressor==1` | 12198 | 2640 | 0.828 | 0.827 | 0.832 | 0.831 |
| `fast_progressor==0` | 12203 | 892 | 0.884 | 0.891 | 0.895 | 0.894 |
| `primer_landmark==1` | 6704 | 1207 | 0.868 | 0.868 | 0.870 | 0.871 |
| `primer_landmark==0` | 18657 | 2527 | 0.877 | 0.877 | 0.882 | 0.880 |

![Subgrups OOF (deglucio2)](deglucio2/plots/fig_subgroups_cv.png)

## pes5 — Pèrdua de pes >= 5% (necessitat)

### 1. Comparativa de famílies (5-fold CV sobre `train`)

| Família | AUC 3m | AUC 6m (± DE fold) | AUC 12m | ECE-AJ 6m | Brier 6m | Pred mitjana 6m | Obs AJ 6m | Millors hiperparàmetres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.799 | 0.772 ± 0.009 | 0.751 | 0.0449 | 0.1948 | 0.276 | 0.299 | `{"C": 0.003, "l1_ratio": 0.75}` |
| Spline GAM | 0.797 | 0.772 ± 0.016 | 0.757 | 0.0171 | 0.1871 | 0.280 | 0.299 | `{"C": 0.01, "n_knots": 3}` |
| Decision Tree | 0.771 | 0.754 ± 0.008 | 0.737 | 0.0208 | 0.1969 | 0.277 | 0.299 | `{"max_depth": 8, "min_samples_leaf": 2000}` |
| HistGBM | 0.809 | 0.783 ± 0.010 | 0.764 | 0.0162 | 0.1837 | 0.286 | 0.299 | `{"l2_regularization": 50.0, "learning_rate": 0.02, "max_depth": 4, "min_samples_leaf": 400}` |
| HistGBM Mono | 0.803 | 0.777 ± 0.011 | 0.757 | 0.0151 | 0.1857 | 0.284 | 0.299 | `{"l2_regularization": 10.0, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 500}` |
| XGBoost | 0.813 | 0.785 ± 0.010 | 0.769 | 0.0126 | 0.1819 | 0.289 | 0.299 | `{"max_depth": 5, "reg_lambda": 2.0}` |

![Calibració OOF (pes5)](pes5/plots/fig_calibration_cv.png)

### 2. Estabilitat de l'altiplà d'hiperparàmetres (5-fold CV)

| Grid | Configs | Millor AUC 6m | Mediana AUC | DE AUC | IQR AUC | Rang AUC | % <=0.005 del millor | Millor ECE 6m | Mediana ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 35 | 0.7726 | 0.7660 | 0.0018 | 0.0010 | 0.0075 | 14.3% | 0.0159 | 0.0169 |
| spline_gam | 20 | 0.7720 | 0.7710 | 0.0005 | 0.0008 | 0.0017 | 100.0% | 0.0159 | 0.0184 |
| tree | 30 | 0.7539 | 0.7392 | 0.0208 | 0.0181 | 0.0631 | 20.0% | 0.0162 | 0.0215 |
| hgb_struct | 25 | 0.7801 | 0.7786 | 0.0010 | 0.0017 | 0.0039 | 100.0% | 0.0125 | 0.0166 |
| hgb_reg | 20 | 0.7831 | 0.7790 | 0.0036 | 0.0048 | 0.0121 | 55.0% | 0.0129 | 0.0195 |
| hgb_mono | 2 | 0.7770 | 0.7755 | 0.0021 | 0.0015 | 0.0030 | 100.0% | 0.0151 | 0.0206 |
| xgb | 16 | 0.7850 | 0.7831 | 0.0024 | 0.0030 | 0.0064 | 75.0% | 0.0126 | 0.0169 |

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

### 3. Explicabilitat (CV / train)

#### Coeficients estandarditzats Logistic (Top-15, 5 folds)

![Coeficients estandarditzats Logistic (Top-15, 5 folds)](pes5/plots/fig_logistic_coefs.png)

#### Efectes parcials Spline GAM

![Efectes parcials Spline GAM](pes5/plots/fig_spline_partial_effects.png)

#### Importància per permutació HGB (Top-15, fold 0 val)

![Importància per permutació HGB (Top-15, fold 0 val)](pes5/plots/fig_hgb_perm_importance.png)

- Regles clíniques de l'arbre de decisió: [`tree_rules.txt`](pes5/tree_rules.txt)

### 4. Ablació de parsimònia (5-fold CV)

| Model | Conjunt (vars) | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- |
| HistGBM | v5_full (61) | 0.783 | 0.764 | 0.0162 | 0.1837 |
| HistGBM | clinical_core_menjar (12) | 0.769 | 0.753 | 0.0108 | 0.1883 |
| HistGBM | bedside_5_menjar (5) | 0.759 | 0.746 | 0.0124 | 0.1921 |
| Logistic | v5_full (61) | 0.772 | 0.751 | 0.0449 | 0.1948 |
| Logistic | clinical_core_menjar (12) | 0.763 | 0.748 | 0.0424 | 0.1979 |
| Logistic | bedside_5_menjar (5) | 0.757 | 0.749 | 0.0442 | 0.2007 |
| Spline GAM | v5_full (61) | 0.772 | 0.757 | 0.0171 | 0.1871 |
| Spline GAM | clinical_core_menjar (12) | 0.766 | 0.748 | 0.0169 | 0.1899 |
| Spline GAM | bedside_5_menjar (5) | 0.758 | 0.748 | 0.0206 | 0.1930 |

![Ablació de parsimònia (pes5)](pes5/plots/fig_parsimony_cv.png)

### 5. Estabilitat multi-seed (`seeds 0..4` en 5-fold CV)

| Model | AUC 6m (mitjana ± DE) | AUC 12m (mitjana ± DE) | ECE-AJ 6m (mitjana ± DE) | Brier 6m (mitjana ± DE) |
| --- | --- | --- | --- | --- |
| HistGBM | 0.7825 ± 0.0005 | 0.7648 ± 0.0006 | 0.0157 ± 0.0008 | 0.1838 ± 0.0002 |
| HistGBM Mono | 0.7763 ± 0.0005 | 0.7553 ± 0.0010 | 0.0154 ± 0.0007 | 0.1861 ± 0.0002 |
| XGBoost | 0.7847 ± 0.0003 | 0.7688 ± 0.0004 | 0.0134 ± 0.0005 | 0.1820 ± 0.0002 |

### 6. Sensibilitat a la censura per intervals (`mid / hi / lo` en 5-fold CV)

| Model | Mode censura | n landmarks | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | mid | 22117 | 0.772 | 0.751 | 0.0449 | 0.1948 |
| Spline GAM | mid | 22117 | 0.772 | 0.757 | 0.0171 | 0.1871 |
| HistGBM | mid | 22117 | 0.783 | 0.764 | 0.0162 | 0.1837 |
| Logistic | hi | 22117 | 0.786 | 0.759 | 0.0531 | 0.1762 |
| Spline GAM | hi | 22117 | 0.788 | 0.770 | 0.0151 | 0.1688 |
| HistGBM | hi | 22117 | 0.796 | 0.778 | 0.0176 | 0.1659 |
| Logistic | lo | 20620 | 0.720 | 0.682 | 0.0428 | 0.2053 |
| Spline GAM | lo | 20620 | 0.729 | 0.701 | 0.0188 | 0.1954 |
| HistGBM | lo | 20620 | 0.746 | 0.719 | 0.0120 | 0.1900 |

### 7. Robustesa per subgrups OOF (AUC 6m)

| Subgrup | n | Esdev. 6m | Logistic AUC 6m | Spline GAM AUC 6m | HistGBM AUC 6m | HistGBM Mono AUC 6m |
| --- | --- | --- | --- | --- | --- | --- |
| `inici_bulbar==1` | 3785 | 1270 | 0.738 | 0.743 | 0.752 | 0.745 |
| `inici_bulbar==0` | 17236 | 3583 | 0.773 | 0.773 | 0.785 | 0.778 |
| `home==1` | 13907 | 3271 | 0.773 | 0.775 | 0.785 | 0.780 |
| `home==0` | 8210 | 1900 | 0.772 | 0.767 | 0.780 | 0.773 |
| `escala_R==1` | 12510 | 2665 | 0.755 | 0.755 | 0.768 | 0.761 |
| `escala_R==0` | 9607 | 2506 | 0.789 | 0.789 | 0.798 | 0.792 |
| `fast_progressor==1` | 10405 | 2928 | 0.752 | 0.747 | 0.763 | 0.756 |
| `fast_progressor==0` | 10410 | 1924 | 0.768 | 0.774 | 0.784 | 0.777 |
| `primer_landmark==1` | 6639 | 2039 | 0.695 | 0.698 | 0.709 | 0.698 |
| `primer_landmark==0` | 15478 | 3132 | 0.814 | 0.812 | 0.823 | 0.819 |

![Subgrups OOF (pes5)](pes5/plots/fig_subgroups_cv.png)

## vni_proc — VNI (procediment)

### 1. Comparativa de famílies (5-fold CV sobre `train`)

| Família | AUC 3m | AUC 6m (± DE fold) | AUC 12m | ECE-AJ 6m | Brier 6m | Pred mitjana 6m | Obs AJ 6m | Millors hiperparàmetres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.837 | 0.834 ± 0.010 | 0.840 | 0.0132 | 0.1073 | 0.116 | 0.119 | `{"C": 0.01, "l1_ratio": 0.25}` |
| Spline GAM | 0.835 | 0.835 ± 0.011 | 0.841 | 0.0123 | 0.1056 | 0.118 | 0.119 | `{"C": 0.01, "n_knots": 3}` |
| Decision Tree | 0.802 | 0.796 ± 0.006 | 0.801 | 0.0077 | 0.1142 | 0.115 | 0.119 | `{"max_depth": 8, "min_samples_leaf": 1000}` |
| HistGBM | 0.852 | 0.846 ± 0.008 | 0.848 | 0.0104 | 0.1029 | 0.122 | 0.119 | `{"l2_regularization": 10.0, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 800}` |
| HistGBM Mono | 0.848 | 0.843 ± 0.009 | 0.845 | 0.0120 | 0.1044 | 0.122 | 0.119 | `{"l2_regularization": 10.0, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 500}` |
| XGBoost | 0.856 | 0.850 ± 0.008 | 0.854 | 0.0114 | 0.1028 | 0.122 | 0.119 | `{"max_depth": 5, "reg_lambda": 10.0}` |
| Ackrivo 2019 | 0.797 | 0.790 ± 0.005 | 0.818 | 0.0141 | 0.1163 | 0.120 | 0.119 | `{"C": 0.05, "l1_ratio": 0.0}` |

![Calibració OOF (vni_proc)](vni_proc/plots/fig_calibration_cv.png)

### 2. Estabilitat de l'altiplà d'hiperparàmetres (5-fold CV)

| Grid | Configs | Millor AUC 6m | Mediana AUC | DE AUC | IQR AUC | Rang AUC | % <=0.005 del millor | Millor ECE 6m | Mediana ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 35 | 0.8345 | 0.8329 | 0.0008 | 0.0011 | 0.0030 | 100.0% | 0.0126 | 0.0134 |
| spline_gam | 20 | 0.8353 | 0.8331 | 0.0010 | 0.0015 | 0.0035 | 100.0% | 0.0121 | 0.0129 |
| tree | 30 | 0.7963 | 0.7546 | 0.0311 | 0.0412 | 0.0980 | 6.7% | 0.0077 | 0.0092 |
| hgb_struct | 25 | 0.8456 | 0.8441 | 0.0012 | 0.0015 | 0.0038 | 100.0% | 0.0102 | 0.0125 |
| hgb_reg | 20 | 0.8461 | 0.8445 | 0.0031 | 0.0034 | 0.0096 | 80.0% | 0.0104 | 0.0129 |
| hgb_mono | 2 | 0.8439 | 0.8437 | 0.0003 | 0.0002 | 0.0004 | 100.0% | 0.0120 | 0.0121 |
| xgb | 16 | 0.8508 | 0.8484 | 0.0027 | 0.0036 | 0.0076 | 75.0% | 0.0114 | 0.0119 |

**Heatmaps 2D per família:**

- [heatmap_logistic.png](vni_proc/plots/heatmap_logistic.png)
  ![heatmap_logistic.png](vni_proc/plots/heatmap_logistic.png)
- [heatmap_spline_gam.png](vni_proc/plots/heatmap_spline_gam.png)
  ![heatmap_spline_gam.png](vni_proc/plots/heatmap_spline_gam.png)
- [heatmap_tree.png](vni_proc/plots/heatmap_tree.png)
  ![heatmap_tree.png](vni_proc/plots/heatmap_tree.png)
- [heatmap_hgb_struct.png](vni_proc/plots/heatmap_hgb_struct.png)
  ![heatmap_hgb_struct.png](vni_proc/plots/heatmap_hgb_struct.png)
- [heatmap_hgb_reg.png](vni_proc/plots/heatmap_hgb_reg.png)
  ![heatmap_hgb_reg.png](vni_proc/plots/heatmap_hgb_reg.png)
- [heatmap_xgb.png](vni_proc/plots/heatmap_xgb.png)
  ![heatmap_xgb.png](vni_proc/plots/heatmap_xgb.png)

### 3. Explicabilitat (CV / train)

#### Coeficients estandarditzats Logistic (Top-15, 5 folds)

![Coeficients estandarditzats Logistic (Top-15, 5 folds)](vni_proc/plots/fig_logistic_coefs.png)

#### Efectes parcials Spline GAM

![Efectes parcials Spline GAM](vni_proc/plots/fig_spline_partial_effects.png)

#### Importància per permutació HGB (Top-15, fold 0 val)

![Importància per permutació HGB (Top-15, fold 0 val)](vni_proc/plots/fig_hgb_perm_importance.png)

- Regles clíniques de l'arbre de decisió: [`tree_rules.txt`](vni_proc/tree_rules.txt)

### 4. Ablació de parsimònia (5-fold CV)

| Model | Conjunt (vars) | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- |
| HistGBM | v5_full (61) | 0.846 | 0.848 | 0.0104 | 0.1029 |
| HistGBM | clinical_core_respirar (12) | 0.838 | 0.837 | 0.0100 | 0.1058 |
| HistGBM | bedside_5_respirar (5) | 0.818 | 0.820 | 0.0089 | 0.1096 |
| Logistic | v5_full (61) | 0.834 | 0.840 | 0.0132 | 0.1073 |
| Logistic | clinical_core_respirar (12) | 0.824 | 0.830 | 0.0169 | 0.1101 |
| Logistic | bedside_5_respirar (5) | 0.808 | 0.818 | 0.0151 | 0.1126 |
| Spline GAM | v5_full (61) | 0.835 | 0.841 | 0.0123 | 0.1056 |
| Spline GAM | clinical_core_respirar (12) | 0.828 | 0.831 | 0.0130 | 0.1083 |
| Spline GAM | bedside_5_respirar (5) | 0.811 | 0.817 | 0.0122 | 0.1114 |

![Ablació de parsimònia (vni_proc)](vni_proc/plots/fig_parsimony_cv.png)

### 5. Estabilitat multi-seed (`seeds 0..4` en 5-fold CV)

| Model | AUC 6m (mitjana ± DE) | AUC 12m (mitjana ± DE) | ECE-AJ 6m (mitjana ± DE) | Brier 6m (mitjana ± DE) |
| --- | --- | --- | --- | --- |
| HistGBM | 0.8448 ± 0.0008 | 0.8461 ± 0.0006 | 0.0102 ± 0.0007 | 0.1033 ± 0.0001 |
| HistGBM Mono | 0.8434 ± 0.0007 | 0.8463 ± 0.0007 | 0.0121 ± 0.0006 | 0.1046 ± 0.0001 |
| XGBoost | 0.8501 ± 0.0007 | 0.8538 ± 0.0004 | 0.0109 ± 0.0010 | 0.1026 ± 0.0001 |

### 6. Sensibilitat a la censura per intervals (`mid / hi / lo` en 5-fold CV)

| Model | Mode censura | n landmarks | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | mid | 29300 | 0.834 | 0.840 | 0.0132 | 0.1073 |
| Spline GAM | mid | 29300 | 0.835 | 0.841 | 0.0123 | 0.1056 |
| HistGBM | mid | 29300 | 0.846 | 0.848 | 0.0104 | 0.1029 |
| Logistic | hi | 29300 | 0.842 | 0.848 | 0.0135 | 0.0972 |
| Spline GAM | hi | 29300 | 0.843 | 0.851 | 0.0109 | 0.0956 |
| HistGBM | hi | 29300 | 0.855 | 0.857 | 0.0095 | 0.0935 |
| Logistic | lo | 28521 | 0.804 | 0.813 | 0.0124 | 0.1023 |
| Spline GAM | lo | 28521 | 0.805 | 0.815 | 0.0082 | 0.1006 |
| HistGBM | lo | 28521 | 0.817 | 0.822 | 0.0069 | 0.0981 |

### 7. Robustesa per subgrups OOF (AUC 6m)

| Subgrup | n | Esdev. 6m | Logistic AUC 6m | Spline GAM AUC 6m | HistGBM AUC 6m | HistGBM Mono AUC 6m |
| --- | --- | --- | --- | --- | --- | --- |
| `inici_bulbar==1` | 5621 | 581 | 0.802 | 0.788 | 0.804 | 0.800 |
| `inici_bulbar==0` | 22416 | 1991 | 0.845 | 0.849 | 0.858 | 0.855 |
| `home==1` | 18325 | 1740 | 0.846 | 0.852 | 0.858 | 0.856 |
| `home==0` | 10975 | 1034 | 0.813 | 0.807 | 0.825 | 0.821 |
| `escala_R==1` | 16818 | 2284 | 0.794 | 0.796 | 0.807 | 0.806 |
| `escala_R==0` | 12482 | 490 | 0.806 | 0.798 | 0.822 | 0.816 |
| `fast_progressor==1` | 14027 | 1855 | 0.809 | 0.807 | 0.817 | 0.813 |
| `fast_progressor==0` | 14029 | 759 | 0.836 | 0.843 | 0.856 | 0.852 |
| `primer_landmark==1` | 7261 | 733 | 0.814 | 0.816 | 0.825 | 0.819 |
| `primer_landmark==0` | 22039 | 2041 | 0.844 | 0.844 | 0.855 | 0.854 |

![Subgrups OOF (vni_proc)](vni_proc/plots/fig_subgroups_cv.png)

## vc50 — Capacitat vital < 50% (necessitat)

### 1. Comparativa de famílies (5-fold CV sobre `train`)

| Família | AUC 3m | AUC 6m (± DE fold) | AUC 12m | ECE-AJ 6m | Brier 6m | Pred mitjana 6m | Obs AJ 6m | Millors hiperparàmetres |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Logistic | 0.884 | 0.872 ± 0.006 | 0.874 | 0.0170 | 0.1285 | 0.190 | 0.202 | `{"C": 0.03, "l1_ratio": 1.0}` |
| Spline GAM | 0.886 | 0.873 ± 0.003 | 0.875 | 0.0144 | 0.1269 | 0.187 | 0.202 | `{"C": 0.05, "n_knots": 3}` |
| Decision Tree | 0.871 | 0.862 ± 0.009 | 0.843 | 0.0141 | 0.1340 | 0.190 | 0.202 | `{"max_depth": 6, "min_samples_leaf": 250}` |
| HistGBM | 0.897 | 0.884 ± 0.004 | 0.884 | 0.0121 | 0.1222 | 0.194 | 0.202 | `{"l2_regularization": 0.5, "learning_rate": 0.02, "max_depth": 5, "min_samples_leaf": 400}` |
| HistGBM Mono | 0.896 | 0.883 ± 0.004 | 0.882 | 0.0124 | 0.1230 | 0.194 | 0.202 | `{"l2_regularization": 10.0, "learning_rate": 0.05, "max_depth": 3, "min_samples_leaf": 500}` |
| XGBoost | 0.898 | 0.885 ± 0.005 | 0.886 | 0.0112 | 0.1218 | 0.195 | 0.202 | `{"max_depth": 5, "reg_lambda": 2.0}` |
| Ackrivo 2019 | 0.870 | 0.859 ± 0.013 | 0.848 | 0.0219 | 0.1369 | 0.212 | 0.202 | `{"C": 0.05, "l1_ratio": 0.0}` |

![Calibració OOF (vc50)](vc50/plots/fig_calibration_cv.png)

### 2. Estabilitat de l'altiplà d'hiperparàmetres (5-fold CV)

| Grid | Configs | Millor AUC 6m | Mediana AUC | DE AUC | IQR AUC | Rang AUC | % <=0.005 del millor | Millor ECE 6m | Mediana ECE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic | 35 | 0.8725 | 0.8692 | 0.0014 | 0.0022 | 0.0047 | 100.0% | 0.0126 | 0.0147 |
| spline_gam | 20 | 0.8740 | 0.8716 | 0.0014 | 0.0023 | 0.0048 | 100.0% | 0.0144 | 0.0169 |
| tree | 30 | 0.8620 | 0.8512 | 0.0183 | 0.0133 | 0.0545 | 30.0% | 0.0109 | 0.0190 |
| hgb_struct | 25 | 0.8833 | 0.8814 | 0.0008 | 0.0007 | 0.0033 | 100.0% | 0.0121 | 0.0138 |
| hgb_reg | 20 | 0.8846 | 0.8821 | 0.0029 | 0.0032 | 0.0103 | 75.0% | 0.0116 | 0.0162 |
| hgb_mono | 2 | 0.8835 | 0.8831 | 0.0006 | 0.0004 | 0.0009 | 100.0% | 0.0124 | 0.0141 |
| xgb | 16 | 0.8860 | 0.8844 | 0.0019 | 0.0020 | 0.0056 | 93.8% | 0.0112 | 0.0131 |

**Heatmaps 2D per família:**

- [heatmap_logistic.png](vc50/plots/heatmap_logistic.png)
  ![heatmap_logistic.png](vc50/plots/heatmap_logistic.png)
- [heatmap_spline_gam.png](vc50/plots/heatmap_spline_gam.png)
  ![heatmap_spline_gam.png](vc50/plots/heatmap_spline_gam.png)
- [heatmap_tree.png](vc50/plots/heatmap_tree.png)
  ![heatmap_tree.png](vc50/plots/heatmap_tree.png)
- [heatmap_hgb_struct.png](vc50/plots/heatmap_hgb_struct.png)
  ![heatmap_hgb_struct.png](vc50/plots/heatmap_hgb_struct.png)
- [heatmap_hgb_reg.png](vc50/plots/heatmap_hgb_reg.png)
  ![heatmap_hgb_reg.png](vc50/plots/heatmap_hgb_reg.png)
- [heatmap_xgb.png](vc50/plots/heatmap_xgb.png)
  ![heatmap_xgb.png](vc50/plots/heatmap_xgb.png)

### 3. Explicabilitat (CV / train)

#### Coeficients estandarditzats Logistic (Top-15, 5 folds)

![Coeficients estandarditzats Logistic (Top-15, 5 folds)](vc50/plots/fig_logistic_coefs.png)

#### Efectes parcials Spline GAM

![Efectes parcials Spline GAM](vc50/plots/fig_spline_partial_effects.png)

#### Importància per permutació HGB (Top-15, fold 0 val)

![Importància per permutació HGB (Top-15, fold 0 val)](vc50/plots/fig_hgb_perm_importance.png)

- Regles clíniques de l'arbre de decisió: [`tree_rules.txt`](vc50/tree_rules.txt)

### 4. Ablació de parsimònia (5-fold CV)

| Model | Conjunt (vars) | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- |
| HistGBM | v5_full (61) | 0.884 | 0.884 | 0.0121 | 0.1222 |
| HistGBM | clinical_core_respirar (12) | 0.873 | 0.860 | 0.0142 | 0.1302 |
| HistGBM | bedside_5_respirar (5) | 0.849 | 0.841 | 0.0120 | 0.1398 |
| Logistic | v5_full (61) | 0.872 | 0.874 | 0.0170 | 0.1285 |
| Logistic | clinical_core_respirar (12) | 0.865 | 0.852 | 0.0253 | 0.1354 |
| Logistic | bedside_5_respirar (5) | 0.850 | 0.843 | 0.0200 | 0.1411 |
| Spline GAM | v5_full (61) | 0.873 | 0.875 | 0.0144 | 0.1269 |
| Spline GAM | clinical_core_respirar (12) | 0.867 | 0.855 | 0.0222 | 0.1327 |
| Spline GAM | bedside_5_respirar (5) | 0.851 | 0.847 | 0.0177 | 0.1386 |

![Ablació de parsimònia (vc50)](vc50/plots/fig_parsimony_cv.png)

### 5. Estabilitat multi-seed (`seeds 0..4` en 5-fold CV)

| Model | AUC 6m (mitjana ± DE) | AUC 12m (mitjana ± DE) | ECE-AJ 6m (mitjana ± DE) | Brier 6m (mitjana ± DE) |
| --- | --- | --- | --- | --- |
| HistGBM | 0.8844 ± 0.0005 | 0.8842 ± 0.0009 | 0.0104 ± 0.0012 | 0.1218 ± 0.0003 |
| HistGBM Mono | 0.8823 ± 0.0005 | 0.8806 ± 0.0009 | 0.0124 ± 0.0009 | 0.1229 ± 0.0003 |
| XGBoost | 0.8855 ± 0.0002 | 0.8857 ± 0.0008 | 0.0135 ± 0.0017 | 0.1217 ± 0.0001 |

### 6. Sensibilitat a la censura per intervals (`mid / hi / lo` en 5-fold CV)

| Model | Mode censura | n landmarks | AUC 6m | AUC 12m | ECE-AJ 6m | Brier 6m |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic | mid | 17136 | 0.872 | 0.874 | 0.0170 | 0.1285 |
| Spline GAM | mid | 17136 | 0.873 | 0.875 | 0.0144 | 0.1269 |
| HistGBM | mid | 17136 | 0.884 | 0.884 | 0.0121 | 0.1222 |
| Logistic | hi | 17136 | 0.878 | 0.877 | 0.0206 | 0.1169 |
| Spline GAM | hi | 17136 | 0.881 | 0.880 | 0.0137 | 0.1153 |
| HistGBM | hi | 17136 | 0.890 | 0.890 | 0.0088 | 0.1106 |
| Logistic | lo | 16465 | 0.831 | 0.839 | 0.0149 | 0.1398 |
| Spline GAM | lo | 16465 | 0.833 | 0.839 | 0.0150 | 0.1375 |
| HistGBM | lo | 16465 | 0.850 | 0.853 | 0.0125 | 0.1322 |

### 7. Robustesa per subgrups OOF (AUC 6m)

| Subgrup | n | Esdev. 6m | Logistic AUC 6m | Spline GAM AUC 6m | HistGBM AUC 6m | HistGBM Mono AUC 6m |
| --- | --- | --- | --- | --- | --- | --- |
| `inici_bulbar==1` | 2804 | 547 | 0.840 | 0.845 | 0.844 | 0.838 |
| `inici_bulbar==0` | 13196 | 1599 | 0.878 | 0.880 | 0.891 | 0.891 |
| `home==1` | 10873 | 1362 | 0.872 | 0.875 | 0.884 | 0.885 |
| `home==0` | 6263 | 961 | 0.868 | 0.868 | 0.880 | 0.876 |
| `escala_R==1` | 14609 | 1913 | 0.868 | 0.868 | 0.879 | 0.878 |
| `escala_R==0` | 2527 | 410 | 0.886 | 0.895 | 0.904 | 0.902 |
| `fast_progressor==1` | 8225 | 1654 | 0.844 | 0.841 | 0.851 | 0.851 |
| `fast_progressor==0` | 8229 | 599 | 0.869 | 0.873 | 0.889 | 0.888 |
| `primer_landmark==1` | 4990 | 813 | 0.849 | 0.859 | 0.865 | 0.863 |
| `primer_landmark==0` | 12146 | 1510 | 0.885 | 0.883 | 0.894 | 0.894 |

![Subgrups OOF (vc50)](vc50/plots/fig_subgroups_cv.png)

## joint_proc — Model conjunt procediments (Nutrició / Respiració / Mort)

### Resultats per causa (5-fold CV)

| Causa | Família | AUC 3m | AUC 6m (± DE fold) | AUC 12m | ECE-AJ 6m | Brier 6m | Pred 6m | Obs AJ 6m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nutrició | Logistic | 0.889 | 0.883 ± 0.008 | 0.874 | 0.0076 | 0.0805 | 0.084 | 0.086 |
| Nutrició | Spline GAM | 0.887 | 0.884 ± 0.009 | 0.875 | 0.0051 | 0.0801 | 0.085 | 0.086 |
| Nutrició | HistGBM | 0.899 | 0.893 ± 0.007 | 0.884 | 0.0050 | 0.0784 | 0.086 | 0.086 |
| Nutrició | XGBoost | 0.901 | 0.896 ± 0.008 | 0.887 | 0.0057 | 0.0788 | 0.087 | 0.086 |
| Respiració | Logistic | 0.839 | 0.838 ± 0.010 | 0.847 | 0.0094 | 0.0947 | 0.093 | 0.094 |
| Respiració | Spline GAM | 0.838 | 0.838 ± 0.010 | 0.848 | 0.0081 | 0.0933 | 0.094 | 0.094 |
| Respiració | HistGBM | 0.852 | 0.848 ± 0.010 | 0.854 | 0.0085 | 0.0924 | 0.095 | 0.094 |
| Respiració | XGBoost | 0.857 | 0.852 ± 0.009 | 0.860 | 0.0081 | 0.0926 | 0.095 | 0.094 |
| Mort | Logistic | 0.928 | 0.905 ± 0.012 | 0.870 | 0.0041 | 0.0588 | 0.066 | 0.062 |
| Mort | Spline GAM | 0.928 | 0.908 ± 0.010 | 0.872 | 0.0046 | 0.0589 | 0.065 | 0.062 |
| Mort | HistGBM | 0.931 | 0.911 ± 0.008 | 0.875 | 0.0032 | 0.0583 | 0.064 | 0.062 |
| Mort | XGBoost | 0.933 | 0.914 ± 0.007 | 0.880 | 0.0096 | 0.0583 | 0.066 | 0.062 |

### Discriminació «Respiració abans que Nutrició» a 12 mesos

| Família | AUC 12m (Resp. primer) | n total | n Resp. primer | n Nutr. primer |
| --- | --- | --- | --- | --- |
| Logistic | 0.847 | 5659 | 2923 | 2736 |
| Spline GAM | 0.847 | 5659 | 2923 | 2736 |
| HistGBM | 0.849 | 5659 | 2923 | 2736 |
| XGBoost | 0.853 | 5659 | 2923 | 2736 |

## joint_nec — Model conjunt necessitats (Nutrició / Respiració / Mort)

### Resultats per causa (5-fold CV)

| Causa | Família | AUC 3m | AUC 6m (± DE fold) | AUC 12m | ECE-AJ 6m | Brier 6m | Pred 6m | Obs AJ 6m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Nutrició | Logistic | 0.860 | 0.859 ± 0.016 | 0.854 | 0.0249 | 0.1403 | 0.161 | 0.169 |
| Nutrició | Spline GAM | 0.861 | 0.862 ± 0.014 | 0.857 | 0.0197 | 0.1376 | 0.163 | 0.169 |
| Nutrició | HistGBM | 0.870 | 0.870 ± 0.011 | 0.862 | 0.0111 | 0.1338 | 0.170 | 0.169 |
| Nutrició | XGBoost | 0.874 | 0.876 ± 0.013 | 0.867 | 0.0068 | 0.1326 | 0.168 | 0.169 |
| Respiració | Logistic | 0.883 | 0.868 ± 0.013 | 0.859 | 0.0080 | 0.1183 | 0.126 | 0.134 |
| Respiració | Spline GAM | 0.890 | 0.872 ± 0.011 | 0.858 | 0.0120 | 0.1165 | 0.125 | 0.134 |
| Respiració | HistGBM | 0.900 | 0.886 ± 0.010 | 0.868 | 0.0066 | 0.1132 | 0.130 | 0.134 |
| Respiració | XGBoost | 0.902 | 0.891 ± 0.009 | 0.876 | 0.0084 | 0.1136 | 0.130 | 0.134 |
| Mort | Logistic | 0.908 | 0.884 ± 0.037 | 0.869 | 0.0064 | 0.0413 | 0.036 | 0.029 |
| Mort | Spline GAM | 0.891 | 0.868 ± 0.042 | 0.846 | 0.0107 | 0.0421 | 0.035 | 0.029 |
| Mort | HistGBM | 0.922 | 0.895 ± 0.030 | 0.847 | 0.0031 | 0.0412 | 0.029 | 0.029 |
| Mort | XGBoost | 0.926 | 0.903 ± 0.031 | 0.843 | 0.0065 | 0.0430 | 0.032 | 0.029 |

### Discriminació «Respiració abans que Nutrició» a 12 mesos

| Família | AUC 12m (Resp. primer) | n total | n Resp. primer | n Nutr. primer |
| --- | --- | --- | --- | --- |
| Logistic | 0.819 | 4042 | 1793 | 2249 |
| Spline GAM | 0.824 | 4042 | 1793 | 2249 |
| HistGBM | 0.827 | 4042 | 1793 | 2249 |
| XGBoost | 0.832 | 4042 | 1793 | 2249 |
