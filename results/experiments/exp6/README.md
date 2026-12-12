# R1 · Comparació de les quatre línies

## Reproducció

Python 3.12, dependències d'experiments/requirements-exp6.txt, dades preparades segons [exp4](../exp4_joint/README.md). Execució local amb quatre fils i una RTX 4050 per a les xarxes. Els identificadors, els historials i les prediccions individuals queden a data_proc/pilot/exp6, fora de git.

```bash
umask 077
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.exp6_data
python -m experiments.exp6_voice
python -m experiments.exp6_states
python -m experiments.exp6_neural
python -m experiments.exp6_compare
python -m unittest discover -s tests
```

## Comparació longitudinal

Cinc folds de train separats per pacient. Mateixes visites i covariables clíniques que a exp4 audit, sense braç de tractament, durada dins l'assaig ni nombre de visites. El temps zero és cada visita elegible, separada almenys 60 dies de l'anterior seleccionada. Seguiment limitat als dos dominis, dates als punts mitjans amb refinament de sonda per esdeveniments adversos, censura dels intervals solapats i marge exploratori de 60 dies per a defuncions. Es mantenen els mesos parcials censurats del model original. Prediccions internes, sense validació externa ni ús de test.

* joint_nec compara Q3 ≤ 2 amb capacitat vital < 50% predita. 4.108 persones, 11.355 visites i 3.028 visites amb ordre avaluable.
* joint_proc compara sonda i ventilació inferides. 6.875 persones, 24.856 visites i 5.224 visites amb ordre avaluable. Les decisions i els rebutjos poden modificar les etiquetes.
* clinical és l'XGBoost de referència. states també utilitza XGBoost i aprèn transicions mensuals entre cinc estats amb covariables congelades a la visita. Des de cap esdeveniment es pot passar a nutrició, respiració o mort. Des d'un únic esdeveniment es pot passar a tots dos o mort. Aquests dos últims estats són absorbents. Es permet una transició per mes. Els dos esdeveniments dins d'un mateix mes no es poden representar com dues transicions. El temps entre fites és una esperança condicionada a assolir totes dues abans dels 12 mesos. La comparació de temps avalua només els casos amb totes dues observades, enfront de la mediana de train.
* grud utilitza una GRU-D amb atenció, màscares de dades absents i decaïment après segons el temps des de cada observació. Rep fins a deu visites seleccionades. multitask afegeix predicció de Q3, capacitat vital percentual i pes a 3 i 6 mesos amb pèrdua Huber ponderada per 0,12. Les etiquetes auxiliars provenen de la mesura més propera dins de ±30 dies. Les mesures absents es descarten de la pèrdua. La comparació amb l'última observació usa els casos disponibles per a ambdós mètodes. Normalització ajustada a train, 14 èpoques fixes, cap selecció per la partició de validació.
* summary.tsv mostra mitjanes entre folds. La mètrica principal és l'AUC de respiració abans de nutrició als 12 mesos condicionada a haver observat un dels dos esdeveniments. delta, lo i hi són la diferència amb clinical i l'interval percentil del 95% amb 2.000 remostrejos aparellats de pacients per fold. L'interval és condicional als ajustos i no corregeix selecció de models. Les AUC individuals usen controls lliures d'esdeveniments i l'ECE es calcula per decils amb Aalen–Johansen. Sense IPCW. Les visites repetides tenen el mateix pes. Hi ha selecció per supervivència, seguiment i admissió als assaigs. Les mètriques buides reflecteixen falta de casos o controls o tasques no aplicables.

## VOC-ALS

S'han extret trets cepstrals, activitat, energia i durada dels 1.224 WAV de 153 participants. S'agrupen vuit tasques per persona. Només s'avaluen els 102 participants amb ELA (18 amb Q3 ≤ 2). Regressió logística regularitzada, escalat dins del fold, 10 repeticions de 5 folds estratificats. AUC mitjana 0,816 amb tasques separades, precisió mitjana (AP) 0,635 i Brier 0,106. Amb edat i sexe, AUC 0,619. La detecció és transversal i exploratòria. No s'han unit cohorts ni s'ha inferit el risc futur d'un enregistrament.

## Conclusió

El model multiestat és el millor dels tres candidats longitudinals per discriminar l'ordre. Respecte de l'XGBoost clínic, el canvi d'AUC és +0,00114 (IC 95% de −0,00175 a +0,00404) per als deterioraments i +0,00042 (−0,00163 a +0,00237) per als procediments. No hi ha una millora concloent. L'ECE del multiestat a sis mesos empitjora lleugerament en deterioraments i millora en procediments. Les dues xarxes presenten AUC d'ordre inferiors amb aquesta configuració.

El multiestat discrimina si apareixeran tots dos esdeveniments en un any amb AUC 0,845 per a deterioraments i 0,846 per a procediments (2.484 i 8.521 visites avaluables). En les 821 i 839 visites respectivament amb tots dos esdeveniments observats, l'error absolut mitjà del temps entre fites és 1,74 i 1,79 mesos davant d'1,61 i 1,62 de la mediana. No recomanem estimar una finestra d'intervenció amb aquest resultat.

En joint_nec, la xarxa multitarea redueix l'error absolut mitjà de capacitat vital als sis mesos de 14,23 a 10,41 punts percentuals respecte a mantenir l'última mesura. No millora el pes ni Q3 respecte d'aquesta referència. Convé mantenir XGBoost com a referència i estudiar el multiestat per a la probabilitat conjunta.
