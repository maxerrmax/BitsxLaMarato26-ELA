# Sensibilitat de la censura del model conjunt

Script: `experiments/sens_censura.py`.
- **Dades:** només entrenament (7.800 pacients), validació creuada de 5 folds per pacient.
- **Model:** multiestat de cinc estats amb 53 variables, igual per a totes les combinacions.
- **Intervals de confiança:** IC95% per bootstrap de pacients (300 rèpliques).
- **Reproducció:** amb la política actual (censura dels intervals solapats i marge de mort de 60 dies), reprodueix `exp6`: 6.875 pacients i 24.856 landmarks a joint_proc; 4.108 pacients i 11.355 landmarks a joint_nec.

## Resultats (marge de mort de 60 dies)

| Objectiu | Intervals solapats | AUC ordre 12 m [IC95%] | AUC nutr. 6 m | AUC resp. 6 m | Incidència AJ nutr. 12 m | Casos amb tots dos |
|---|---|---|---|---|---|---|
| Procediment | censurar (actual) | 0,881 [0,866–0,895] | 0,907 | 0,857 | 13,7% | 839 |
| Procediment | punt mig | **0,853 [0,834–0,870]** | 0,902 | 0,857 | 15,9% | 880 |
| Necessitat | censurar (actual) | 0,869 [0,849–0,886] | 0,877 | 0,910 | 19,4% | 821 |
| Necessitat | punt mig | **0,840 [0,819–0,859]** | 0,879 | 0,909 | 21,9% | 989 |

## Conclusions

1. **L'AUC de l'ordre baixa ~0,03 quan els solapaments no es censuren.** Els pacients en què la nutrició i la respiració passen gairebé alhora (154 a procediment, 131 a necessitat) són justament els difícils d'ordenar. Censurar-los els treu de l'avaluació. La xifra honesta de l'ordre és **≈0,85 (procediment) i ≈0,84 (necessitat)**.
2. **La discriminació de cada esdeveniment i el calibratge són robustos.** L'AUC a 6 mesos canvia ≤0,005 entre polítiques, i el risc predit mitjà segueix la incidència d'Aalen–Johansen en totes les combinacions (`taula.tsv`).
3. **La censura amaga 2–2,5 punts d'incidència nutricional a 12 mesos.**
4. **La "mort primer" no està identificada.** A 12 mesos passa del 0% (marge de 0 dies) al 14,6% (180 dies) a procediment, i del 0% al 5,7% a necessitat. No s'ha de mostrar com a predicció ni a la vista familiar.
5. **L'AUC de tots dos esdeveniments depèn del marge:** a procediment passa de 0,905 (0 dies) a 0,842 (180 dies).

**Limitació de la política "punt mig":** en cas d'empat exacte, l'ordre és nutrició primer (ordre de `build_landmarks`). Per tant, la incidència nutricional d'aquesta política pot estar lleugerament sobreestimada.
