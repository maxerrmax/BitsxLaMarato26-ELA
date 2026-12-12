# Quan aporta valor prioritzar una valoració segons el risc?

[Corbes a 3, 6 i 12 mesos en PDF](figures/corbes_decisio.pdf) · [API](figures/api_6m.png) · [Demostració](figures/demo_6m.png) · [Taula completa](resultats/corbes.tsv) · [Selecció a sis mesos](resultats/sis_mesos.tsv)

A sis mesos, el benefici net estimat del model supera el de valorar tothom i el de no valorar ningú en els 46 llindars estudiats del 5 al 50 % per a cada fita i vista. La incertesa importa. Per a la ventilació inferida a la demostració, al 50 %, l’interval inclou el zero. A tres mesos, per a deglució, el benefici estimat és negatiu al 47–50 % a l’API i al 42 % i 45–50 % a la demostració.

## Exemple amb un llindar il·lustratiu del 15 % a sis mesos

Cada fila considera una decisió independent. Es prioritza una valoració si el risc predit de la fita com a primer esdeveniment és com a mínim del 15 %. El benefici net s’expressa en encerts equivalents per 100 visites després de penalitzar les falses alarmes. No valorar ningú té benefici zero.

| Vista | Fita | Visites prioritzades | Model (IC 95 %) | Valorar tothom |
|---|---|---:|---:|---:|
| API | Gastrostomia inferida | 16,22 % | 3,49 (3,04–3,90) | −8,60 |
| API | Ventilació inferida | 20,78 % | 3,57 (3,08–4,05) | −6,21 |
| API | Deglució Q3 ≤ 2 | 27,42 % | 6,14 (5,18–7,02) | −3,41 |
| API | Capacitat vital < 50 % | 29,72 % | 8,70 (7,80–9,60) | −1,39 |
| Demo | Gastrostomia inferida | 16,34 % | 3,42 (2,98–3,85) | −8,60 |
| Demo | Ventilació inferida | 15,06 % | 2,63 (2,23–2,99) | −6,21 |
| Demo | Deglució Q3 ≤ 2 | 26,11 % | 5,70 (4,64–6,77) | −3,44 |
| Demo | Capacitat vital < 50 % | 23,62 % | 7,46 (6,39–8,56) | −3,44 |

Al 15 %, una falsa alarma pesa 0,15/0,85 encerts. El llindar s’ha de justificar segons el cost de la valoració i de perdre un cas. Aquest exercici exploratori no estableix cap llindar clínic ni mesura complicacions evitades.

## Mètode i límits

- Referència completa de les [ablacions](../ablacions/README.md), XGBoost de cinc estats i 45 variables de formulari. Prediccions fora de mostra en cinc particions per pacient de l’entrenament de PRO-ACT. El test queda reservat.
- Cada visita pesa igual. Els procediments inclouen 24.856 visites de 6.875 persones. Per al deteriorament hi ha 11.355 visites de 4.108 persones a l’API i 6.684 de 2.489 a la demo amb FVC percentual disponible. Les diferències entre vistes poden reflectir la selecció de la població.
- A cada llindar p, el benefici net és la fracció prioritzada multiplicada per (incidència acumulada al grup prioritzat − p)/(1 − p). Per valorar tothom s’utilitza la incidència global. El guany és la diferència respecte de la millor alternativa entre tothom i ningú. El TSV dona les magnituds per visita.
- Incidència d’Aalen–Johansen amb la mort i l’altra fita com a riscos competitius. S’assumeix censura independent dins de cada grup analitzat. Al TSV, la causa 1 és nutricional i la 2 respiratòria.
- A sis mesos, 1.000 remostreigs aparellats per pacient amb prediccions fixes als llindars del 5, 10, 15, 20, 30 i 50 %. Intervals puntuals del model respecte de zero i de la diferència respecte de valorar tothom. No incorporen la variació del reentrenament ni correcció per comparacions múltiples.

## Reproducció

Des de l’arrel amb l’entorn d’entrenament activat. Si falten les prediccions privades, executeu primer el mòdul validació.ablacions.codi.entrena amb umask 077.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
python -m validació.corbes_decisio.codi.calcula
python -m validació.corbes_decisio.codi.figures
```
