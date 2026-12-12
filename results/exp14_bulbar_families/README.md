# Inici bulbar: un altre tipus de model ho faria millor? (exp14)

**Pregunta.** En els pacients d'inici bulbar, el model de l'app (XGBoost de cinc estats) encerta menys la deglució ≤2. Un altre algorisme, o un model entrenat només amb bulbars, ho faria millor?

**Mètode.** Cinc famílies de classificadors amb les mateixes 45 variables de l'app: regressió logística L2, bosc aleatori, HistGradientBoosting, LightGBM i xarxa neuronal (MLP). Cadascuna s'entrena de dues maneres: amb tots els pacients i només amb els bulbars (especialista).
- Pregunta binària: nutrició primer en ≤6 mesos contra cap esdeveniment en 6 mesos.
- Mateixes visites bulbars i mateixes 5 particions per pacient que el model de l'app (prediccions de l'exp13); només entrenament, el test no es toca.
- Diferència d'AUC amb IC95% de 1.000 remostreigs aparellats per pacient.

**Resultat** (`metriques.tsv`, AUC a 6 mesos en bulbars, diferència contra l'app):

| Model | Entrenat amb | Deglució ≤2 (300 casos) | Gastrostomia (856 casos) |
|---|---|---|---|
| **Cinc estats (app)** | tots | **0,771** | **0,817** |
| LightGBM | tots | 0,764 (−0,008 [−0,036, +0,017]) | 0,822 (+0,005 [−0,004, +0,013]) |
| Bosc aleatori | tots | 0,751 (−0,020 [−0,046, +0,007]) | 0,815 (−0,002) |
| HistGBM | tots | 0,749 (−0,022 [−0,050, +0,003]) | 0,814 (−0,002) |
| Logística | tots | 0,735 (−0,036 [−0,069, −0,004]) | 0,821 (+0,004 [−0,007, +0,015]) |
| Xarxa neuronal | tots | 0,721 (−0,050 [−0,083, −0,015]) | 0,811 (−0,006) |
| LightGBM | només bulbars | 0,730 (−0,041 [−0,076, −0,007]) | 0,807 (−0,009) |
| Bosc aleatori | només bulbars | 0,724 (−0,047 [−0,074, −0,021]) | 0,814 (−0,003) |
| HistGBM | només bulbars | 0,723 (−0,048 [−0,084, −0,014]) | 0,805 (−0,012) |
| Logística | només bulbars | 0,714 (−0,057 [−0,091, −0,025]) | 0,817 (+0,000) |
| Xarxa neuronal | només bulbars | 0,685 (−0,087 [−0,131, −0,041]) | 0,799 (−0,018 [−0,032, −0,004]) |

**Lectura.**
- Cap família supera el model de l'app en la deglució dels bulbars; a la gastrostomia totes empaten (IC amb el zero).
- Els especialistes (només bulbars) són sempre pitjors: amb ~400 pacients bulbars per partició no hi ha prou dades, i el model general aprèn coses útils de la resta.
- A més, el model de l'app dona totes les preguntes coherents entre si (ordre, totes dues, horitzons), cosa que un classificador binari no fa.

**Decisió.** Es manté el model de l'app. Juntament amb l'exp13 i `exploracio_bulbar/`, els resultats són compatibles amb la hipòtesi que el límit és la informació que porten les dades clíniques més que l'algorisme, tot i que no ho demostren.

Ús: `python -m experiments.exp14_bulbar_families` (requereix l'exp13 fet).
