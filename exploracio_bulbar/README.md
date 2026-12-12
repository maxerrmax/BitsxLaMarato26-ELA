# Per què costa més predir la deglució en l’ELA d’inici bulbar?

**Decisió de l’equip proposada.** Mantenir el model general de cinc estats i 45 variables. Les vuit estratègies estudiades aporten millores parcials. La composició de les visites ajuda a entendre la diferència de rendiment, però encara queda incertesa sobre les causes.

## Quina pregunta fem?

Des de cada visita elegible, estimem si la deglució arribarà a Q3 ≤ 2 abans del deteriorament respiratori o la mort durant els sis mesos següents. Q3 és la pregunta de deglució de l’ALSFRS-R. Un 4 indica deglució normal i un 3, dificultats inicials. El tipus d’inici descriu com va començar la malaltia. Q3 descriu la situació a la visita.

Amb els camps de la demostració, les visites amb Q3 = 3 representen el **71,1 %** de les d’inici bulbar i el **25,2 %** de les d’altres inicis. Per tant, molts dels casos bulbars que volem distingir ja comparteixen una puntuació propera al llindar. Dues persones amb Q3 = 3 poden tenir ritmes de progressió molt diferents.

## Què passa si comparem visites amb el mateix Q3?

| Q3 actual | Visites d’inici bulbar | Altres inicis coneguts | AUC bulbar | AUC altres | Diferència d’AUC i IC del 95 % |
|---|---:|---:|---:|---:|---:|
| Totes | 747 | 5.934 | 0,754 | 0,858 | −0,104 [−0,169, −0,044] |
| 3 | 531 | 1.494 | 0,718 | 0,694 | +0,024 [−0,060, +0,107] |
| 4 | 216 | 4.439 | 0,691 | 0,804 | −0,113 [−0,239, −0,001] |

Amb Q3 = 3, l’interval admet diferències en totes dues direccions. Amb Q3 = 4 persisteix una diferència desfavorable al grup bulbar, amb només 28 visites amb esdeveniment i un interval ampli. La hipòtesi que la gravetat inicial explica tota la diferència queda oberta. Caldria estudiar també la trajectòria, la durada de la malaltia i el seguiment.

Els grups sumen 348 i 2.140 persones respectivament. Una persona pot aportar visites a les dues files de Q3. Una visita d’altres inicis queda fora de les files 3 i 4. Les visites amb tipus d’inici desconegut queden fora de la comparació. L’AUC global inclou parelles amb Q3 diferents i per això pot superar les dues AUC estratificades.

El model s’ha avaluat amb prediccions fora de mostra de cinc particions per pacient de l’entrenament de PRO-ACT. Els controls continuen lliures d’esdeveniments a sis mesos. Els intervals provenen de 2.000 remostreigs per pacient dins de cada grup, amb prediccions fixes. Són comparacions exploratòries sense correcció per multiplicitat. L’anàlisi del subgrup va sorgir després de revisar resultats històrics.

[Recomptes i AUC](resultats/q3.tsv) · [Diferències i intervals](resultats/contrast_q3.tsv) · [Codi](codi/analisi_q3.py)

## Què hem provat?

1. [Calibratge de referència](resultats/calibratge_demo/resum.txt). A sis mesos el risc mitjà predit en inici bulbar és del 28,8 % i la incidència estimada amb Aalen–Johansen és del 32,9 %.
2. [Primera ronda](resultats/bulbar_demo/README.md). Recalibratge de l’intercept, especialista, doble pes i combinació al 50 %. L’intercept aproxima el risc mitjà al 33,4 %. Aplicar-lo a altres horitzons requeriria comprovar la coherència de totes les probabilitats.
3. [Segona ronda](resultats/experts_bulbars/README.md). Recalibratge conjunt, pes optimitzat, correcció residual i pes adaptatiu. Per als procediments inferits, les dues correccions milloren la pèrdua mensual en les cinc particions. La correcció residual sobreestima el risc de ventilació als dotze mesos. Per a la deglució, el pes adaptatiu puja l’AUC a 0,761 però empitjora l’error de calibratge.

![Canvi en la pèrdua mensual amb intervals per pacient](resultats/experts_bulbars/comparacio.png)

## Com reproduir-ho

Executeu les ordres des de l’arrel del repositori amb l’entorn d’entrenament activat. La preparació llegeix la partició privada local de 7.800 pacients. Els fitxers intermedis per visita es desen a la memòria cau privada de data_proc. Si ja disposeu de la memòria cau de la segona ronda, podeu executar directament l’última ordre.

```bash
umask 077
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python -m exploracio_bulbar.codi.calibratge_demo --train data_proc/pilot/data_proc/train
python -m exploracio_bulbar.codi.bulbar_demo.estudi
python -m exploracio_bulbar.codi.experts_bulbars.prepara
python -m exploracio_bulbar.codi.experts_bulbars.avalua
python -m exploracio_bulbar.codi.experts_bulbars.owen
python -m exploracio_bulbar.codi.experts_bulbars.figura
python -m exploracio_bulbar.codi.analisi_q3
```
