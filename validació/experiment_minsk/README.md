# Experiment amb les gravacions de Minsk

Vam fer servir el [conjunt de dades de Minsk](https://www.kaggle.com/datasets/daniilkrasnoproshin/amyotrophic-lateral-sclerosis-als/data) per veure si les variables acústiques que extraiem a VOC-ALS també eren informatives en altres gravacions. El conjunt conté vocals /a/ i /i/ gravades amb mòbil de 31 persones amb ELA i 33 controls.

Els models de veu V0 i V5 necessiten vuit tasques i es van entrenar per estimar l’ítem de deglució Q3. Com que a Minsk tenim àudios de les vocals A i I i manca el Q3, vam entrenar un classificador auxiliar per distingir els dos grups. Vam extreure 66 variables acústiques comunes de les dues vocals i vam entrenar el classificador amb VOC-ALS. Després el vam avaluar a Minsk sense reajustar-lo.

El classificador va obtenir una AUC de **0,75** a Minsk (IC del 95 % de 0,62 a 0,88). L’error de calibratge (ECE) va ser de **0,24**. En una prova separada, un classificador podia distingir de quin conjunt venia cada gravació amb una AUC de **0,94**. La mateixa prova abans d’harmonitzar els àudios donava una AUC de 1,00. Les diferències continuen sent detectables després del preprocés. Com que volem que les persones es gravin des de casa, harmonitzem els àudios per reduir les diferències de format i banda entre dispositius. La prova compara cohorts i no permet atribuir tota la diferència al micròfon.

Vam mantenir el model de veu de l’aplicació i vam deixar el classificador auxiliar com a experiment. Per validar externament la predicció de deglució ens caldria una cohort amb les tasques de veu requerides i el Q3.

## Codi i resultats

Els scripts 01, 05 i 06 extreuen variables, avaluen el classificador auxiliar i comparen la procedència abans i després d’harmonitzar els àudios. Les [mètriques del classificador](resultats/expC_metriques.tsv) i les [mètriques de procedència](resultats/expD_classificador_procedencia.tsv) són agregades.

Amb l’entorn d’entrenament i les dependències de requirements.txt, cal situar el CSV original a data/raw/Minsk2020_ALS_dataset.csv i el [repositori dels autors](https://github.com/Mak-Sim/Minsk2020_ALS_database) a data/raw/github_Minsk2020, dins d’aquesta carpeta. L’execució també necessita les dades locals de VOC-ALS i el paquet de veu del projecte.

```bash
umask 077
python experiments/01_extreu_caracteristiques.py
python experiments/05_expC_validacio_externa.py
python experiments/06_expD_canvi_domini.py
```
