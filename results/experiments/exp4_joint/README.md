# R1 · Quin deteriorament apareix abans?

Pilot de recerca sobre PRO-ACT. Les dues carpetes PRO-ACT coincideixen byte a byte. Els àudios VOC-ALS pertanyen a una cohort diferent. No es dupliquen pacients ni es vinculen les cohorts.

## Reproducció

Des de l'arrel del repositori amb Python 3.12 i les dependències de `experiments/requirements-exp4.txt`. La preparació només és necessària una vegada. Tots els fitxers individuals queden sota data_proc, exclòs de git.

```bash
umask 077
mkdir -p data_proc/pilot
(
  cd data_proc/pilot
  python ../../src/01_etiquetes.py ../../data/ELA/2026_07_28_PROACT_ALL_FORMS
  python ../../src/01b_split_pacients.py ../../data/ELA/2026_07_28_PROACT_ALL_FORMS
)
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -m experiments.exp4_joint --targets joint_nec --folds 0 1 2 3 4
python -m experiments.exp4_joint --targets joint_proc --folds 0 1 2 3 4
```

Per completar procediments a MN5 amb dades preparades sota data_proc/train, executar:

```bash
python -m experiments.exp4_joint --root data_proc --targets joint_proc --folds 0 1 2 3 4 --jobs 8 --out results/experiments/exp4_mn5
```

## Disseny

* Validació per pacient dins de train. Cada observació és una visita seleccionada amb separació mínima de 60 dies. S'estima la incidència acumulada del primer esdeveniment a 3, 6 i 12 mesos amb mort competitiva.
* joint_nec compara Q3 ≤ 2 amb capacitat vital predita < 50% (FVC o SVC). Són indicadors de deteriorament. joint_proc usa les etiquetes indirectes de gastrostomia i VNI del projecte.
* Anàlisi de sensibilitat. S'utilitza el punt mitjà entre visites, amb dates d'esdeveniments adversos per a gastrostomia quan aplica. Si els intervals se solapen, es censura a l'inici del primer interval. Es limita el seguiment a l'última observació comuna dels dos dominis, amb un marge exploratori de 60 dies per a morts registrades. S'eliminen visites sense seguiment. Aquest marge pot infraestimar morts tardanes i requereix sensibilitat a altres valors.
* Es retiren braç de tractament, riluzol, El Escorial, retard diagnòstic i IMC i el seu canvi per evitar agregacions sense garantia temporal. XGBoost de referència es torna a entrenar amb aquests criteris. LightGBM i CatBoost afegeixen vuit canvis mensualitzats des de la visita seleccionada anterior. Blend és la mitjana de les tres incidències. La comparació combina canvis de model i predictors.
* AUC per causa amb controls lliures d'esdeveniments, ECE per decils amb Aalen–Johansen. L'AUC d'ordre només inclou visites amb un dels dos desenllaços observat en 12 mesos. Les visites es ponderen per igual. No hi ha IPCW ni intervals de confiança. Les diferències són exploratòries i no es poden comparar directament amb el test històric.

## Resultats locals

En 4.108 pacients i 11.355 visites de joint_nec, 3.028 visites permeten avaluar l'ordre. La mitjana de les AUC d'ordre puja de 0,8696 a 0,8732 amb blend, amb guany als cinc folds. L'ECE a sis mesos empitjora de 0,0157 a 0,0185 en deglució i de 0,0191 a 0,0211 en respiració. En joint_proc (6.875 pacients, 24.856 visites, 5.224 amb ordre avaluable), el blend puja de 0,8804 a 0,8811 en AUC d’ordre en la mitjana dels cinc folds. Cap model entrenat s’ha publicat.

## Comprovacions de biaix

Cada temps zero correspon a la visita de predicció. L'estimació està condicionada a haver arribat a la visita sense cap esdeveniment previ observat i disposar de seguiment. En queden fora els casos prevalents i els pacients sense mesures suficients. L'entrada a l'assaig pot seleccionar progressions més lentes. Aquest disseny no recupera el risc des de l'inici de símptomes ni corregeix la selecció de PRO-ACT. No disposem de validació externa o temporal.

```bash
python -m experiments.exp4_joint --jobs 4 --folds 0 1 2 3 4 --audit
python -m experiments.exp4_joint --jobs 4 --folds 0 1 2 3 4 --calibrate
python -m unittest discover -s tests
```

* A `audit/` i `calibrated/` s'exclouen també mesos d'estudi i nombre de visites. La disponibilitat de proves, l'escala i el temps des de la darrera mesura encara poden reflectir protocols. En tots els models, el mes de predicció és l'horitzó del risc discret.
* A `audit/` s'entrenen tres XGBoost amb quatre folds. `clinical` utilitza les variables filtrades. `no_q3` exclou deglució i totes les característiques que la contenen (suma bulbar, pendents, acceleració, ràtio i progressió). `core5` conserva edat, parla, salivació, capacitat vital percentual i canvi de pes. La definició del desenllaç és idèntica. Q3 observat abans de l'esdeveniment pot informar sobre la proximitat al llindar.
* A `calibrated/` cada rotació separa tres folds per entrenar, un per ajustar pesos i interceptes per causa, i un altre per avaluar. El calibratge optimitza la versemblança mensual amb regularització L2. Els mesos incomplets censurats s'ometen en aquest ajust. El model base manté l'expansió mensual original. La barreja calibrada combina probabilitats condicionals mensuals i reconstrueix incidències competidores. Cal comparar-la amb els models del mateix directori perquè la mida d'entrenament és diferent.
* Les columnes bulbar i nonbulbar corresponen a l'esdeveniment nutricional primer a sis mesos per lloc d'inici conegut. Els valors pred i obs són la mitjana predita i la incidència estimada per Aalen–Johansen. Les mètriques buides indiquen massa pocs casos o controls. Cap llindar d'alerta ni indicació d'intervenció queda validat amb aquests experiments.

### Resultats de l'ablació

Mitjanes dels cinc folds, AUC de l'esdeveniment nutricional primer a sis mesos i de l'ordre a dotze mesos.

| Model | Sonda inferida | Ordre procediments | Q3 ≤ 2 | Ordre deteriorament |
|---|---:|---:|---:|---:|
| Referència amb mesos i visites | 0,9060 | 0,8804 | 0,8770 | 0,8696 |
| Clínic | 0,9056 | 0,8809 | 0,8764 | 0,8700 |
| Sense Q3 ni derivats | 0,8977 | 0,8758 | 0,8599 | 0,8560 |
| Cinc variables | 0,8863 | 0,8417 | 0,8420 | 0,8523 |

En el model clínic, l'AUC per a sonda inferida és 0,819 en inici bulbar i 0,896 en inici no bulbar. El risc mitjà predit en inici bulbar és 23,37% davant del 23,82% estimat. Per a Q3 ≤ 2, l'AUC és 0,761 i 0,873 respectivament, amb un risc predit del 33,71% i observat del 34,80% en inici bulbar. Són desenllaços conjunts en validació creuada i no reprodueixen la comparació del model individual en test.

### Pesos apresos i recalibratge

Amb tres folds d'entrenament, l'AUC d'ordre del deteriorament és 0,8679 per XGBoost, 0,8718 per la mitjana i 0,8723 per la barreja ajustada. L'ECE respiratori a sis mesos empitjora de 0,0191 a 0,0243 amb l'ajust. Per a procediments les AUC d'ordre són 0,8780, 0,8794 i 0,8791. No hi ha una millora consistent que justifiqui substituir XGBoost. Recomanem mantenir la variant clínica sense variables de protocol com a referència de recerca.
