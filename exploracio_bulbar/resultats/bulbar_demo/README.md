# Deglució als sis mesos segons el tipus d’inici

La pregunta és si podem estimar millor la probabilitat que Q3 baixi a 2 o menys abans de la fita respiratòria o la mort. L’anàlisi reprodueix els camps de la demostració i requereix FVC percentual disponible a les visites d’avaluació.

## Reproducció

Des de l’arrel del projecte, amb la partició d’entrenament local de 7.800 pacients i XGBoost 3.4.1, executeu l’ordre següent.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 data_proc/pilot/venv/bin/python -m exploracio_bulbar.codi.bulbar_demo.estudi
```

El model de referència té cinc estats i 45 variables. Cada pacient pertany a una sola de les cinc particions. L’entrenament utilitza totes les visites elegibles del conjunt de desenvolupament de cada partició. A l’avaluació s’aplica la mateixa màscara de camps de la demostració a totes les alternatives.

- **A.** Ajust de l’intercept en l’escala logística només en inici bulbar. Dins de cada partició externa es generen prediccions internes fora de mostra amb les quatre particions restants. Es tria el desplaçament que iguala el risc mitjà a la incidència d’Aalen–Johansen. Aquest ajust s’aplica només a un desenllaç i horitzó. Per desplegar-lo caldria preservar la coherència de totes les probabilitats.
- **B.** Model amb els mateixos hiperparàmetres ajustat exclusivament amb pacients d’inici bulbar i aplicat a aquest subgrup.
- **C.** Doble representació de les visites d’inici bulbar en l’entrenament. La duplicació es fa dins de cada partició d’entrenament. Amb el submostreig aleatori d’XGBoost, repetir files i assignar pesos poden donar resultats diferents.
- **D.** Mitjana a parts iguals del model general i l’especialitzat per a l’inici bulbar.

A, B i D mantenen les prediccions generals per a la resta. El total inclou els pacients de tipus d’inici desconegut. Les visites repetides contribueixen a les mètriques i es remostregen juntes per pacient.

## Lectura dels resultats

AUC més alta indica millor discriminació. Els controls continuen sense cap esdeveniment als sis mesos. L’ECE mesura l’error absolut mitjà ponderat entre prediccions i incidència observada en deu grups de risc. Un valor més baix indica més bon calibratge per decils.

A metriques.tsv cada delta és la diferència respecte de la referència. Els límits inf i sup són percentils del 95 % de 1.000 remostreigs aparellats per pacient amb models i límits dels decils fixos. L’anàlisi exploratòria deixa fora la variabilitat de reentrenar i la correcció per comparacions múltiples. La selecció del subgrup respon a una limitació coneguda després de veure els resultats històrics. Caldria una cohort nova per confirmar qualsevol millora.

## Conclusions

En 348 pacients d’inici bulbar amb 747 visites, la incidència estimada és del 32,9 %. La referència prediu el 28,8 % i A el 33,4 %. A redueix l’ECE de 0,0489 a 0,0334, amb una diferència de −0,0155 i IC95% [−0,0440, +0,0203].

D presenta l’AUC bulbar més alta, de 0,758 davant de 0,754. El canvi és de +0,0038 amb IC95% [−0,0198, +0,0253]. B i C tenen una AUC inferior i un ECE superior al de referència dins del subgrup.

Mantindríem el model actual. Les diferències són incertes i la millor correcció del risc mitjà afecta només un horitzó. Les dades completes de cada alternativa, inclosos el grup global i el d’inici no bulbar, són a [metriques.tsv](metriques.tsv).
