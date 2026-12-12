# Quatre estratègies per als pacients amb inici bulbar

## Protocol

La referència és el model de cinc estats de 45 variables. Per a cada objectiu fem servir les visites elegibles dels pacients d’entrenament, amb els camps que admet la demostració. Per al deteriorament funcional cal FVC percentual disponible. Cada pacient pertany a una sola partició. Conservem la predicció general en inicis desconeguts o no bulbars i en comprovem la igualtat exacta.

En cada partició externa entrenem un model general i un d’específic per als inicis bulbars amb les quatre particions restants. Per aprendre les correccions o els pesos, tornem a separar aquestes quatre particions en tres d’entrenament i una de calibratge. Cada parella de particions excloses comparteix els ajustos compatibles. Això requereix 30 ajustos per objectiu. Les prediccions avaluades a la partició externa queden fora de l’ajust dels experts i de la combinació.

La comparació principal usa la pèrdua logarítmica mitjana de les transicions mensuals observades fins als dotze mesos. Afavoreix les variants que assignen més probabilitat als resultats observats. Inclou el primer i el segon esdeveniment, la permanència i la mort. Els mesos parcials censurats s’exclouen d’aquest càlcul. Mantenim la convenció d’entrenament del model original. Les transicions dins del mateix mes i la censura informativa limiten l’anàlisi. El pes de cada visita depèn dels mesos que podem observar.

Les quatre variants ajusten la matriu de transicions abans de propagar-la. Els coeficients es comparteixen entre mesos i estats. Les penalitzacions són decisions exploratòries fixades abans de comparar els resultats. Les dues mescles combinen probabilitats de transició, de manera que una mitjana final de riscos de la ronda anterior i la barreja mensual poden donar valors diferents.

| Variant | Ajust |
|---|---|
| conjunt | Tres constants per als logaritmes de les raons de probabilitat respecte de la permanència. Penalització quadràtica amb coeficient 1. |
| fix | Pes únic de l’especialista entre 0 i 1 que minimitza la pèrdua interna. També es comproven els extrems. |
| residual | Correccions lineals dels mateixos logaritmes amb intercept, edat, suma bulbar, Q3 i FVC percentual. Penalització 20. |
| adaptatiu | Pes individual amb funció logística de les mateixes variables. Penalització 5. |

Es mantenen les transicions impossibles a zero. Es comproven la suma de les probabilitats, la monotonia de les incidències i la identitat entre els riscos en qualsevol ordre, les primeres fites i la probabilitat de totes dues. A més, es comprova el càlcul longitudinal d’Owen en el cas fictici de dues visites per a deteriorament, amb els models de la partició 0. És una prova del càlcul, amb la integració a la web pendent.

## Fitxers i incertesa

- `joint_nec` correspon al deteriorament i `joint_proc` als procediments inferits. A cada carpeta, `metriques.tsv` dona l’AUC i l’error de calibratge per decils amb Aalen–Johansen als 3, 6 i 12 mesos per a nutrició primer (1) i respiració primer (2). Els controls de l’AUC segueixen lliures d’esdeveniments a l’horitzó. Els casos són visites.
- `comparacio.tsv` conté la pèrdua, el canvi respecte de la referència i els intervals de les diferències en inici bulbar per a la pèrdua i per a l’AUC i l’ECE de nutrició als sis mesos. `pesos.tsv` resumeix la participació de l’especialista.
- Els intervals són percentils del 95 % de 1.000 remostreigs aparellats per pacient, amb prediccions i límits dels decils fixos. L’anàlisi és exploratòria, amb múltiples comparacions, sense incorporar la variabilitat de reentrenar. La tria del subgrup parteix d’una dificultat ja observada. Caldria confirmar els resultats en una nova cohort.

## Reproducció

Des de l’arrel del repositori amb l’entorn d’entrenament i XGBoost 3.4.1. La carpeta privada `data_proc/pilot/experts_bulbars` conté les dades intermèdies. Cal completar la preparació abans d’avaluar i regenerar-la si canvien les dades o els models. El càlcul dels intervals reutilitza el mòdul de la ronda anterior `exploracio_bulbar/codi/bulbar_demo/resum.py`.

```bash
umask 077
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -m exploracio_bulbar.codi.experts_bulbars.prepara
python -m exploracio_bulbar.codi.experts_bulbars.avalua
python -m exploracio_bulbar.codi.experts_bulbars.owen
python -m exploracio_bulbar.codi.experts_bulbars.figura
```

## Resultats i decisió

- Deteriorament funcional, 348 persones i 747 visites d’inici bulbar. El recalibratge conjunt minimitza la pèrdua mensual (0,35295 davant de 0,35793), amb interval de la diferència [−0,01134, +0,00103]. El pes adaptatiu obté la millor AUC de deglució als sis mesos (0,7613 davant de 0,7543), però l’ECE passa de 0,0489 a 0,0519.
- Procediments inferits, 1.268 persones i 4.121 visites d’inici bulbar. La correcció residual obté la pèrdua més baixa (0,29938 davant de 0,30646). Tant aquesta com el recalibratge conjunt milloren les cinc particions respecte de la referència. La diferència entre aquestes dues alternatives requereix una comparació específica.
- Als dotze mesos la correcció residual aproxima la mitjana de gastrostomia primer a la incidència observada (38,93 % i 38,87 %), però sobreestima la ventilació primer (13,58 % i 11,30 %). Als sis mesos tampoc hi ha un guany clar en discriminació per a la gastrostomia.
- Proposta per a la demostració: mantenir la referència i conservar les dues correccions com a candidates per a procediments. El benefici mitjà de les transicions inclou permanència, mort i segones fites i pot diferir del benefici en una fita concreta.

![Inici bulbar i intervals de les diferències](comparacio.png)
