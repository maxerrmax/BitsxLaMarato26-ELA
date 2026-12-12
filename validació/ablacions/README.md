# Què aporta cada bloc de variables al model d’Alè?

## Resultats principals

AUC del primer esdeveniment a sis mesos amb els camps de l’API. Deteriorament funcional inclou 4.108 persones i 11.355 visites. Procediments inclou 6.875 persones i 24.856 visites. Les dues mostres se solapen.

| Informació retirada | Deglució | Capacitat vital | Gastrostomia inferida | Ventilació inferida |
|---|---:|---:|---:|---:|
| Referència completa | 0,877 | 0,908 | 0,906 | 0,852 |
| A · Q3 i derivades | 0,863 | 0,908 | 0,897 | 0,851 |
| B · Bloc bulbar | 0,721 | 0,908 | 0,836 | 0,846 |
| C · Espirometria | 0,878 | 0,768 | 0,902 | 0,822 |
| D · Bloc respiratori | 0,875 | 0,747 | 0,902 | 0,788 |
| E · Tots dos blocs | 0,647 | 0,722 | 0,785 | 0,772 |
| F · Evolució temporal | 0,876 | 0,907 | 0,899 | 0,849 |

![Canvi d’AUC i incertesa per bloc](figures/ablacions.png)

- **Q3 aporta senyal i la resta de variables conserva bona part de la discriminació.** En retirar Q3 i els seus derivats, el canvi d’AUC de gastrostomia és −0,0085 amb IC95% [−0,0114, −0,0055]. Retirar tot el bloc bulbar costa 0,070. Els predictors correlacionats poden substituir part de la informació.
- **L’espirometria és especialment rellevant per al llindar de capacitat vital.** L’AUC cau 0,140 [−0,156, −0,123] i la de ventilació cau 0,030 [−0,036, −0,024]. Ambdues estimacions corresponen a visites on es pot determinar el desenllaç segons el protocol.
- **El valor afegit dels resums temporals és modest.** A partir de la segona visita elegible, retirar-los redueix l’AUC de gastrostomia de 0,912 a 0,903 i la de ventilació de 0,864 a 0,858. Per a la deglució l’interval inclou zero. [Anàlisi de seguiment](resultats/seguiment.tsv)
- **Decisió.** Mantindríem les 45 variables. L’efecte depèn de l’objectiu i del criteri. Per exemple, retirar l’espirometria empitjora la discriminació de ventilació però redueix l’ECE de 0,0082 a 0,0054. A dotze mesos, retirar conjuntament els blocs bulbar i respiratori redueix l’AUC d’ordre funcional de 0,870 a 0,623 i la de procediments de 0,879 a 0,766.

[Funció](resultats/metriques_joint_nec.tsv) · [Procediments](resultats/metriques_joint_proc.tsv) · [Ordre funcional](resultats/ordre_joint_nec.tsv) · [Ordre de procediments](resultats/ordre_joint_proc.tsv)

## Pregunta i disseny

Avaluem fins a quin punt la predicció del primer esdeveniment depèn de l’ítem que defineix la fita, de la resta del domini clínic i de les variables d’evolució. El model de referència és l’XGBoost multiestat de cinc estats de l’aplicació, amb les 45 variables de FORM, el mes i l’estat. Cada variant es torna a entrenar amb els mateixos hiperparàmetres i les mateixes particions. Les etiquetes i els criteris d’elegibilitat es mantenen fixos, inclús quan eliminem la mesura que permet definir la fita.

| Variant | Bloc retirat | Variables disponibles |
|---|---|---:|
| Base | Model complet | 45 |
| A | Q3, pendent de Q3, suma bulbar, pendents i acceleració bulbars, relació bulbar i índex de progressió inicial | 37 |
| B | A més de les d’A, parla, salivació i tipus d’inici bulbar | 34 |
| C | FVC, SVC, capacitat vital combinada, data relativa, pendents, proporcions i origen de la mesura | 33 |
| D | A més de les de C, dispnea, ortopnea, freqüència respiratòria i pendents corresponents | 28 |
| E | Unió dels blocs B i D | 17 |
| F | Pendents, acceleracions, canvis relatius, antiguitat de l’espirometria i índex de progressió inicial | 26 |

[Matriu completa d’exclusions](resultats/exclusions.tsv). El valor 1 indica que la variable queda exclosa. F conserva l’edat, la durada de la malaltia, el perfil clínic i les últimes mesures disponibles, que poden provenir de visites anteriors. Mesura l’aportació dels resums temporals explícits. La utilitat de tornar a valorar el pacient a cada visita és una pregunta diferent.

## Validació

- PRO-ACT, partició d’entrenament de 7.800 persones. Les cinc particions separen pacients. Dos objectius × set configuracions × cinc particions donen 70 ajustos. Cada visita rep una predicció d’un model entrenat amb altres persones.
- Avaluació a 3, 6 i 12 mesos per a nutrició primer i respiració primer. El deteriorament correspon a Q3 ≤ 2 i capacitat vital <50 %. Els procediments són indicadors inferits de gastrostomia i suport ventilatori. La mort competeix amb les dues fites. Es conserva la política de censura del model final.
- Les AUC comparen visites amb la fita com a primer esdeveniment dins l’horitzó amb visites encara lliures d’esdeveniment. L’ECE és l’error de calibratge per decils amb incidència observada d’Aalen–Johansen. L’AUC d’ordre compara les dues fites quan alguna arriba primer dins dels dotze mesos.
- La vista API utilitza les entrades disponibles. La vista demo simula l’absència de litres, SVC, pols i freqüència respiratòria. En deteriorament funcional la demo exigeix FVC percentual disponible. Les comparacions entre variants es fan dins de cada vista.
- Els intervals de la diferència d’AUC a sis mesos provenen de 1.000 remostreigs aparellats per pacient amb les prediccions fixes. Són exploratoris, sense correcció per multiplicitat ni variabilitat de reentrenar. Les variants se solapen i els canvis no són additius.
- L’ablació mesura dependència predictiva. La revisió de fuites requereix comprovar també l’origen i les dates de les dades. El qüestionari antic pot aportar informació respiratòria a través de la dispnea. D i E també retiren aquesta entrada.

## Reproducció

Des de l’arrel del repositori amb l’entorn d’entrenament local, Python 3.12 i XGBoost 3.4.1. La versió original del test històric es va calcular amb XGBoost 3.1.2. Per això la referència de cada delta és el model complet reentrenat en aquesta mateixa execució.

```bash
umask 077
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
python -m validació.ablacions.codi.entrena
python -m validació.ablacions.codi.avalua
python -m validació.ablacions.codi.seguiment
python -m validació.ablacions.codi.figura
```

El primer pas utilitza exclusivament `data_proc/pilot/data_proc/train`. Les prediccions de cada visita queden a la memòria cau privada `data_proc/pilot/ablacions_45`. La carpeta resultats conté taules agregades.
