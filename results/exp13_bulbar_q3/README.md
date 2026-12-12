# Inici bulbar: afegir l'historial de la deglució (exp13)

**Pregunta.** En els pacients d'inici bulbar, el model encerta menys la deglució ≤2. El 71% de les seves visites ja són a Q3 = 3, i el difícil és saber el mes del pas a 2. El model sap on és la deglució, però no quant de temps fa que hi és ni com de de pressa ha baixat darrerament. Ajuda dir-l'hi?

**Mètode.** Model de cinc estats de l'app (45 variables) contra el mateix amb 6 variables més, calculades només amb les visites fins a la data de la visita:
- mesos al nivell actual de Q3 i mesos des de Q3 ≤ 3;
- pendent de Q3 als darrers 120 dies;
- pendents de parla (Q1) i salivació (Q2);
- punts bulbars perduts des de la primera visita.

Validació creuada de 5 particions per pacient, només entrenament (el test no es toca). Diferències amb IC95% de 1.000 remostreigs aparellats per pacient.

**Resultat** (`metriques.tsv`, AUC a 6 mesos):

| Grup | Objectiu | Base | + historial | Diferència [IC95%] |
|---|---|---|---|---|
| Bulbars | deglució ≤2 | 0,771 | 0,772 | +0,000 [−0,007, +0,008] |
| Bulbars amb Q3 = 3 | deglució ≤2 | 0,727 | 0,728 | +0,001 [−0,008, +0,010] |
| Bulbars | gastrostomia | 0,817 | 0,818 | +0,001 [−0,001, +0,003] |
| Bulbars amb Q3 = 3 | gastrostomia | 0,745 | 0,748 | +0,003 [−0,001, +0,008] |
| Global | deglució ≤2 | 0,878 | 0,879 | +0,001 [−0,001, +0,002] |
| Global | gastrostomia | 0,905 | 0,906 | +0,001 [−0,000, +0,001] |

**Decisió.** No es canvia el model. Probablement l'historial ja hi és de manera implícita (pendents, nombre de visites, temps des de l'inici). Amb aquestes dades no hem aconseguit predir millor el moment del pas de 3 a 2; un senyal nou, com la veu, és el pas següent que proposem.

Ús: `python -m experiments.exp13_bulbar_q3 fit` i després `summary`.
