# Inici bulbar · Experiment 5

Avaluació exclusiva en persones amb inici bulbar conegut dins dels cinc folds de train. Es reutilitzen els criteris de seguiment, censura i riscos competitius de [l'experiment 4](../exp4_joint/README.md). Cada predicció parteix d'una visita elegible. No es consulta test. S'exclouen braç de tractament, nombre de visites, mesos d'assaig i els altres camps de l'ablació clínica.

* joint_nec inclou 498 persones i 1.077 visites. L'ordre entre Q3 ≤ 2 i capacitat vital < 50% és avaluable a 12 mesos en 495 visites.
* joint_proc inclou 1.268 persones i 4.121 visites. L'ordre entre sonda i ventilació inferides és avaluable en 1.523 visites.
* clinical és l'XGBoost general. specialist utilitza només casos d'inici bulbar, arbres menys profunds i un llindar menor de pes dels nodes. weighted triplica el pes dels casos bulbars. linear és una regressió logística multinomial regularitzada. Els dos últims incorporen vuit canvis recents. mix indica la mitjana de la incidència acumulada del candidat i de clinical a parts iguals.

## Lectura dels resultats

A summary.tsv la diferència és l'AUC nutricional a sis mesos respecte a clinical. A order.tsv és l'AUC de l'ordre a dotze mesos per a l'anàlisi de l'especialista. Les mitjanes donen el mateix pes a cada fold. Els intervals percentils del 95% provenen de 2.000 remostrejos aparellats de pacients dins de cada fold, mantenint juntes totes les visites. Són condicionals als models ja entrenats i no corregeixen per comparacions múltiples. Els fulls per objectiu detallen els resultats per fold. Un camp buit indica massa pocs casos o controls.

* En deteriorament, mix_specialist millora l'ordre en cinc folds, de 0,8203 a 0,8372 (diferència +0,0169, interval −0,0038 a +0,0374). L'ECE de deglució a sis mesos empitjora de 0,0950 a 0,1075.
* En procediments, mix_linear millora l'AUC de sonda inferida primer a sis mesos de 0,8194 a 0,8232 (diferència +0,0038, interval −0,0012 a +0,0089). L'ECE empitjora de 0,0356 a 0,0411.
* Mantenim la referència clínica. Les mostres petites per decil, la censura, la selecció en assaigs i l'absència de validació externa limiten la interpretació. No s'infereix una data òptima d'intervenció.

## Reproducció

Des de l'arrel amb l'entorn i les dades preparades segons l'experiment 4. Les prediccions individuals es desen localment sota data_proc/pilot, fora de git.

```bash
umask 077
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.exp5_bulbar
python -m experiments.exp5_intervals
python -m unittest discover -s tests
```
