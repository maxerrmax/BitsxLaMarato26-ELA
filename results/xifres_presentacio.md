# Xifres oficials per a la presentació (13/12/2026)

Una sola font de veritat. Cada xifra porta el fitxer que la genera. **No barregeu les columnes de blocs diferents**: el bloc A és el model de l'app; el bloc F és el test històric d'uns comparadors anteriors.

Totes les AUC són dependents del temps. Casos: l'esdeveniment arriba **primer** dins de l'horitzó. Controls: visites encara lliures d'esdeveniments a l'horitzó. L'ECE es calcula per decils contra la incidència d'Aalen–Johansen. Sempre es parteix per pacient: 7.800 pacients d'entrenament en 5 folds; el test (1.951) no s'ha reobert per a l'app.

## A. Model de l'app: 5 estats, 45 variables (sense analítiques), validació creuada
Font: `results/anticipacio_app/resum.txt` (escenari `api`, entorn local de l'app: Python 3.11, XGBoost 3.1). Script: `python -m experiments.anticipacio_app`.

| Objectiu | Nutrició primer, 6 m | Respiració primer, 6 m | Ordre, 12 m | Tots dos, 12 m | ECE nutr. / resp. 6 m |
|---|---|---|---|---|---|
| Procediment (gastrostomia · VNI deduïdes) | **0,905** | **0,853** | 0,879* | 0,844 | 0,007 / 0,010 |
| Necessitat (deglució ≤2 · CV <50%) | **0,878** | **0,908** | 0,871* | 0,844 | 0,009 / 0,011 |

\* Amb la política de censurar els intervals solapats. **La xifra honesta de l'ordre és ≈0,85 (procediment) i ≈0,84 (necessitat)**: vegeu el bloc B.

- Treure les 8 analítiques no costa res: ΔAUC ≤ +0,004, i l'ECE és igual o millor (mateix fitxer).
- Si només hi ha FVC% (sense litres, SVC, pols ni freqüència respiratòria; escenari `demo`), la respiració a 6 m del procediment baixa de 0,853 a 0,819. La resta es manté.
- Amb Q3 = 4 (deglució encara normal), la nutrició a 6 m del procediment té AUC 0,828: el model anticipa abans que la deglució empitjori.
- Amb només els casos de gastrostomia amb data registrada als esdeveniments adversos (146 pacients), l'AUC és 0,921.

## B. Sensibilitat a la censura (model de 5 estats, 53 variables)
Font: `results/sensibilitat_censura/resum.md`. Script: `experiments/sens_censura.py`.
- Ordre a 12 m: 0,881 → **0,853** [0,834–0,870] (procediment) i 0,869 → **0,840** [0,819–0,859] (necessitat), si els solapaments es posen al punt mig en lloc de censurar-los.
- L'AUC a 6 m de cada esdeveniment canvia ≤0,005. El calibratge es manté.
- La proporció de "mort primer" va del 0% al 15% segons el marge de seguiment: **no és identificable** i no es mostra a les famílies.

## C. Subgrups i fuites
- **Bulbars** (5 estats, 53 variables, `results/experiments/exp6/summary.tsv`): nutrició a 6 m 0,822 (procediment) i 0,769 (necessitat), contra 0,907 i 0,877 en global. Rendiment més baix en inici bulbar: és una limitació a declarar.
- **Q3:** retirar Q3 i els seus derivats fa baixar la gastrostomia de 0,906 a 0,898; sense cap ítem bulbar, a 0,860 (`docs/auditoria_entrega.md`, `results/audit/bulbar.tsv`). El model no depèn de la definició de l'etiqueta.
- **Variables de registre de l'assaig** (branca, mesos d'estudi, nombre de visites): retirar-les no canvia res (`results/experiments/exp4_fuites/`).

## D. Comparació amb models publicats
- **Lizio 2026 (AF-PM)**, mateixes visites, model de l'app: discriminació equivalent (0,887 contra 0,879) i calibratge molt millor (ECE 0,010 contra 0,093). Detall al bloc G.
- **Ackrivo 2019** (VNI), test històric: AUC 0,793 contra 0,849 de l'XGBoost (`results/sense_assaig/resum.txt`).

## E. Utilitat clínica (corba de decisió, validació creuada)
Font: `results/audit/decision.tsv`. Script: `python -m experiments.audit_app`.
- Gastrostomia primer a 6 m, llindar del 15%: benefici net 0,035 amb el model, contra −0,086 si s'actua amb tothom. Amb el llindar del 10%: 0,044 contra −0,026.
- És exploratori: no demostra benefici clínic real (cal un estudi prospectiu).

## F. Test històric (una sola avaluació; comparadors de 58 variables, NO el model de l'app)
Font: `results/sense_assaig/resum.txt`.
- Gastrostomia (`gastro_proc`) a 6 m: XGBoost 0,900. VNI (`vni_proc`): 0,849. Conjunt de procediment: nutrició 0,909 i respiració 0,856 a 6 m; respiració abans que nutrició a 12 m, 0,868.
- **No combineu aquestes xifres amb les del bloc A.**

## G. Afinament i comparació amb Lizio (12/12, MN5)
**Afinament** (`results/exp7_tuning/resum.txt`, script `experiments/exp7_tuning.py`):
- Es van provar 36 configuracions (profunditat 3–6, pes mínim de fulla 30–300, 250–800 arbres).
- La configuració es tria amb els folds 0–2 i es confirma amb els folds 3–4, que no han intervingut en la tria.
- La millor guanya +0,001 als folds de selecció. A la confirmació, totes les diferències són ≤0,003 i l'IC inclou el zero (o el toca); l'ECE no millora.
- **Conclusió: cap configuració no millora i es manté la de l'app.** Coherent amb l'exp6: GRU-D i multitasca queden per sota (`results/experiments/exp6/summary.tsv`).

**Lizio 2026 (AF-PM)** (`results/exp8_lizio/resum.txt`, script `experiments/exp8_lizio.py`):
- Comparació sobre les mateixes visites de `joint_proc`, les que tenen FVC% dels últims 120 dies: 3.397 visites de 1.636 pacients, 292 pacients amb el cas.
- Lizio només es pot calcular en aquestes visites. Són ~14% de les 24.856 de `joint_proc` (vegeu el bloc B), perquè PRO-ACT té FVC% en només el 42% dels pacients.

| Model | AUC gastrostomia primer, 6 m [IC95%] | Risc mitjà predit (observat 9,0%) | ECE |
|---|---|---|---|
| Lizio publicat (coeficients del paper) | 0,879 [0,857–0,901] | 18,7% | 0,093 |
| Lizio reajustat a PRO-ACT (les mateixes 3 variables) | 0,883 [0,863–0,905] | — | 0,055 |
| **App (5 estats, 45 variables)** | **0,887** [0,866–0,907] | — | **0,010** |

- **Missatge honest:** en discriminació no hi ha diferència significativa: app − Lizio reajustat = +0,003 [−0,005, +0,012]. L'edat, la subescala bulbar i la FVC% ja ordenen bé els pacients.
- El que aporta el nostre model:
  1. **Calibratge.** La fórmula publicada duplica el risc, perquè la cohort de Lizio tenia un 52,5% de PEG. Fins i tot reajustada, una logística que ignora la censura queda mal calibrada.
  2. Prediu **respiració, ordre i tots dos** amb riscos competitius.
  3. **Funciona sense FVC%** i s'actualitza a cada visita.
- En bulbars (+0,016 [−0,004, +0,035]) i amb Q3 = 4 (+0,030 [−0,008, +0,071]) la tendència és favorable, però no és significativa.

## J. Robustesa del model de l'app (12/12, validació creuada, sense tocar el test)
Font: `results/exp9_robustesa/resum.txt`. Script: `python -m experiments.exp9_robustesa fit` i `summary`. Són les mateixes visites i els mateixos folds que al bloc A. IC95% per bootstrap de pacients.

**1. Contra el model estadístic clàssic** (Cox per causa amb riscos competitius, el que faria un bioestadístic). La diferència és app − Cox:

| Objectiu | Model | Nutrició 6 m | Respiració 6 m | Ordre 12 m |
|---|---|---|---|---|
| Procediment | App (5 estats) | **0,905** | **0,853** | **0,878** |
| | Cox, 11 variables clàssiques | 0,896 (+0,010 [+0,006, +0,014]) | 0,798 (**+0,054** [+0,046, +0,063]) | 0,852 (+0,026 [+0,018, +0,035]) |
| | Cox, les 45 de l'app | 0,897 (+0,008 [+0,005, +0,011]) | 0,836 (+0,016 [+0,011, +0,022]) | 0,872 (+0,007 [+0,001, +0,013]) |
| Necessitat | App (5 estats) | **0,878** | **0,908** | **0,870** |
| | Cox, 11 variables clàssiques | 0,865 (+0,013 [+0,006, +0,020]) | 0,891 (+0,017 [+0,011, +0,024]) | 0,853 (+0,017 [+0,008, +0,026]) |
| | Cox, les 45 de l'app | 0,869 (+0,010 [+0,003, +0,015]) | 0,892 (+0,016 [+0,011, +0,022]) | 0,849 (+0,022 [+0,013, +0,030]) |

- **Els 12 intervals excloen el zero:** l'app millora el mètode estàndard en totes les mètriques. El guany més gran és en la VNI (+0,054). L'ECE de l'app també és igual o millor (0,007–0,011 contra 0,009–0,025).
- Amb la resta de famílies provades (logística, GAM, HistGBM, LightGBM, CatBoost, combinació, GRU-D, multitasca; `results/experiments/exp2_cv_benchmark`, `exp4_joint`, `exp6`), totes les AUC queden dins de ±0,005 o per sota. **El límit és el soroll de les etiquetes, no el model.**

**2. Dades absents a la consulta** (el mateix model, sense reentrenar):
- **Sense pes o sense constants:** cap canvi rellevant (≤0,005).
- **Sense espirometria, procediment:** nutrició 0,898 i respiració 0,815 (−0,038). La predicció de VNI es fa igualment.
- **Sense espirometria, necessitat:** la respiració cau a 0,678, perquè l'objectiu (CV <50%) es defineix amb la mateixa CV. **L'app ja no fa aquesta predicció sense cap CV registrada** (estat `missing_vc_pct`).
- **Només ALSFRS-R i perfil, procediment:** nutrició 0,894 i respiració 0,807.

**3. Població d'una unitat clínica real.** PRO-ACT té un 18% d'inici bulbar i una mediana d'edat de 55 anys. Es repesa perquè s'assembli a:
- **PRECISION-ALS** (Caravaca 2024: 21.820 pacients europeus, bulbar 27,8%, mediana d'edat d'inici 63,9 anys);
- **Lizio 2026** (bulbar 30,8%, mediana d'edat 63,8 anys).

| Procediment | Nutrició 6 m | Respiració 6 m | Risc predit / observat nutrició | Risc predit / observat respiració |
|---|---|---|---|---|
| PRO-ACT | 0,905 | 0,853 | 7,7% / 7,7% | 9,9% / 9,7% |
| Com PRECISION-ALS | 0,901 [0,889–0,913] | 0,858 [0,842–0,871] | 9,7% / 9,9% | 10,2% / 9,7% |
| Com Lizio 2026 | 0,899 [0,888–0,909] | 0,852 [0,837–0,865] | 10,1% / 10,4% | 9,9% / 9,5% |

- **Necessitat, com PRECISION-ALS:** 0,866 i 0,902, amb ECE 0,012/0,012.
- **Missatge:** amb més gent gran i més bulbars, el risc mitjà puja (de 7,7% a 9,7%) i **el calibratge mitjà es manté** (repesament simulat, no una cohort real); la discriminació baixa com a molt 0,012.
- **Límit:** només es corregeixen l'edat i l'inici bulbar. Les diferències de pràctica entre centres (criteris de PEG o de VNI) no es poden simular: per això cal recalibrar a cada hospital.

**Subgrups** (sense pesos; procediment, nutrició i respiració a 6 m):

| Subgrup | Nutrició 6 m | Respiració 6 m |
|---|---|---|
| ≥65 anys | 0,899 | 0,860 |
| Primera visita (pacient nou, sense pendents) | 0,890 | 0,826 |
| Q3 = 4 (deglució normal) | 0,828 | 0,862 |
| Inici bulbar | **0,816** | 0,837 |
| Bulbar i ≥65 anys | 0,805 | 0,839 |

- **El punt feble és l'inici bulbar**, sobretot en necessitat i ≥65 anys (0,718 [0,604–0,823], 48 casos). És una limitació que cal declarar.

## K. Test reservat: el model de l'app amb pacients que mai no ha vist (12/12)
Font: `results/test_app/resum.txt` i `metriques.csv`. Script: `experiments/exp10_test_app.py`.
- Es va fer **una sola avaluació declarada** (`results/test_app/avaluacio_declarada.txt`, escrita abans de llegir el test), autoritzada per l'equip.
- Model: el paquet exacte de l'app. Cap decisió posterior.
- IC95% per bootstrap de pacients.

| Objectiu (pacients) | Nutrició primer, 6 m | Respiració primer, 6 m | Ordre, 12 m (conservadora*) | Tots dos, 12 m | Predit / observat a 6 m |
|---|---|---|---|---|---|
| Procediment (1.716) | **0,917** [0,899–0,933] | **0,858** [0,833–0,882] | 0,882 (**0,862** [0,829–0,891]) | 0,839 | 7,5% / 7,9% · 10,1% / 9,5% |
| Necessitat (1.046) | **0,863** [0,835–0,889] | **0,911** [0,890–0,931] | 0,887 (**0,865** [0,832–0,899]) | 0,806 | 12,3% / 12,6% · 15,7% / 14,9% |
| *Validació creuada (bloc A)* | *0,905 · 0,878* | *0,853 · 0,908* | *0,878 · 0,870* | *0,844* | |

\* Entre parèntesis, amb el punt mig per als casos en què tots dos esdeveniments passen gairebé alhora (la xifra honesta del bloc B).

- **Missatge:** amb 1.951 pacients nous, les xifres coincideixen amb la validació creuada (diferències ≤0,015, dins dels IC), i el calibratge mitjà continua sent bo en aquesta validació interna (ECE 0,010–0,018). **Aquestes són les xifres principals per a la presentació.**
- **Q3 = 4 (deglució encara normal):** nutrició 0,837 (procediment) i 0,807 (necessitat).
- **Limitació important, inici bulbar:** nutrició 0,805 [0,757–0,849] al procediment i **0,667 [0,541–0,779]** a la necessitat (60 casos), amb el risc infraestimat (35,6% predit contra 40,7% observat). En pacients bulbars, el model ordena pitjor qui arribarà abans a deglució ≤2. Cal dir-ho.
- **Només FVC% (els camps de la demo):** el procediment es manté (0,918 i 0,827). A la necessitat la discriminació baixa (0,844 i 0,829) i **el risc queda infraestimat** (8,9% predit contra 12,6% observat; 10,2% contra 14,9%). Les xifres de l'objectiu de necessitat dels pacients de la demo són, doncs, conservadores.

## L. Gastrostomia o VNI "en qualsevol ordre" i prova sense R1/R2 (12/12, validació creuada, sense tocar el test)
Font: `results/exp11_marginal_r1r2/resum.txt`, `marginal.csv` i `sense_r1r2.csv`. Script: `python -m experiments.exp11_marginal_r1r2 fit` i `summary`. Mateixos folds i visites que als blocs A i J (el model complet reprodueix exactament 0,905 / 0,853 / 0,878 i 0,878 / 0,908 / 0,870).

**1. P(esdeveniment en 12 mesos, sigui el primer o el segon).** Surt del mateix model de cinc estats (`predict_states(..., ever=True)`), sense entrenar res. Ara és a la fitxa ("en qualsevol ordre") i a `predict` (bloc `any_order`).

| Esdeveniment, 12 m | AUC [IC95%] | Predit / observat (IPCW) | ECE | Casos (dels quals, com a 2n) | "Primer" sol prediria |
|---|---|---|---|---|---|
| Gastrostomia | 0,861 [0,849–0,874] | 16,9% / 17,3% | 0,013 | 2.792 (472) | 13,4% |
| VNI | 0,803 [0,790–0,818] | 20,4% / 19,7% | 0,024 | 3.271 (367) | 18,0% |
| Deglució ≤2 | 0,831 [0,810–0,850] | 27,6% / 28,5% | 0,020 | 1.856 (468) | 18,9% |
| CV <50% | 0,859 [0,841–0,876] | 31,7% / 31,3% | 0,033 | 1.993 (353) | 25,5% |

- A 6 mesos: gastrostomia 0,886, VNI 0,831, deglució 0,864, CV 0,892 (ECE 0,008–0,018).
- **Missatge:** calibratge mitjà raonable en validació creuada, i respon la pregunta directa del metge. Si només mirem "primer", infraestimem la necessitat de gastrostomia (13,4% contra 17,3%) i sobretot la de deglució ≤2 (18,9% contra 28,5%), perquè entre un 11% i un 25% dels casos hi arriben després de l'altra fita.
- Coherència: P(nutrició) + P(respiració) = P(nutrició primer) + P(respiració primer) + P(tots dos), amb un error de 10⁻¹⁶ (test `tests/test_states_coherence.py`).
- **Límit:** el resultat observat requereix datar la segona fita al punt mig de l'interval; les visites censurades abans de l'any queden fora de l'AUC i es corregeixen amb IPCW al calibratge.

**2. Possible fuga per R1/R2** (dispnea i ortopnea, que podrien estar influïdes per la VNI). Es reentrena el model sense `disp`, `R_2_Orthopnea` ni `pend_disp` (42 variables):

| Objectiu | Nutrició 6 m | Respiració 6 m | Ordre 12 m |
|---|---|---|---|
| Procediment: app → sense R1/R2 | 0,905 → 0,906 | 0,853 → **0,838** (−0,015 [−0,019, −0,011]) | 0,878 → 0,873 |
| Necessitat: app → sense R1/R2 | 0,878 → 0,877 | 0,908 → 0,908 | 0,870 → 0,870 |

- **Missatge:** el model no depèn de R1/R2. Sense aquestes preguntes, la VNI perd 0,015 i continua per sobre del Cox complet (0,798). A la necessitat (CV <50%, que no depèn de la VNI) no canvien res. La dispnea i l'ortopnea són símptomes reals que anticipen la VNI; si hi hagués una fuga, la caiguda seria molt més gran.

## M. Models separats (un per fita) contra el model de cinc estats (12/12, validació creuada, sense tocar el test)
Font: `results/exp12_separats/resum.txt`, `mateixes_visites.csv` i `despres_primer.csv`. Script: `python -m experiments.exp12_separats fit` i `summary`. Mateixes 45 variables i folds; el model separat és l'XGBoost de riscos competitius (fita contra mort) amb els paràmetres congelats de `src/train_final.py`.

**1. Mateixes visites i mateix resultat ("en qualsevol ordre", bloc L).** Diferència separat − cinc estats:

| Fita | 6 m | 12 m |
|---|---|---|
| Gastrostomia | 0,885 contra 0,886 (−0,002 [−0,003, +0,000]) | 0,861 contra 0,861 (+0,000) |
| VNI | 0,830 contra 0,831 (−0,001) | 0,801 contra 0,803 (−0,002) |
| Deglució ≤2 | 0,864 contra 0,864 (−0,001) | 0,831 contra 0,831 (+0,001) |
| CV <50% | 0,892 contra 0,892 (−0,000) | 0,866 contra 0,859 (+0,007 [+0,001, +0,012]) |

- **Empat.** L'antic "els separats són millors" (0,892 i 0,850 a l'exp2) venia de comparar visites diferents: els separats inclouen visites posteriors a l'altra fita.
- El model separat sobreestima lleugerament (gastrostomia: 18,1% predit contra 17,3% observat; el de cinc estats, 16,9%).
- **Si es mostressin junts, es contradirien:** en un 10–31% de les visites, el separat dona menys probabilitat "en qualsevol ordre" que la del cinc estats "primer", cosa impossible.
- **Decisió:** a la fitxa, totes les xifres abans de la primera fita surten del model de cinc estats.

**2. Quan ja consta una fita** (el model de cinc estats no hi prediu res). Ara l'app fa servir el model separat de l'altra fita (`single_form.joblib`, `next` a `predict` i a `/api/predict`):

| Ja consta… | Risc de… | Visites (casos a 6 m) | AUC 6 m [IC95%] | AUC 12 m | Predit / observat 6 m |
|---|---|---|---|---|---|
| VNI | gastrostomia | 1.894 (306) | 0,827 [0,784–0,868] | 0,822 | 21,2% / 25,6% |
| gastrostomia | VNI | 1.517 (201) | 0,747 [0,694–0,799] | 0,653 | 18,1% / 18,5% |
| CV <50% | deglució ≤2 | 1.257 (339) | 0,779 [0,729–0,828] | 0,834 | 37,9% / 38,4% |
| deglució ≤2 | CV <50% | 1.653 (264) | 0,871 [0,836–0,903] | 0,924 | 27,9% / 31,0% |

- **Missatge:** dona una xifra útil just quan la guia EAN demana plantejar la gastrostomia amb la VNI ja posada (0,83). En aquests pacients és menys precís que abans de la primera fita, i la gastrostomia després de VNI queda infraestimada (21% contra 26%).
- La VNI després de la gastrostomia és la més feble (0,75 a 6 m; 0,65 a 12 m): la fitxa ho diu i hi posa el 12 m només com a orientació.

## N. Inici bulbar: exploració i mitigació (12/12, validació creuada, sense tocar el test)
Font: `exploracio_bulbar/resultats/` (`q3.tsv`, `calibratge_demo/resum.tsv`, `bulbar_demo/`, `experts_bulbars/`). Camps de la demo; deglució ≤2 primer a 6 m.
- **Sembla sobretot composició, però no es pot descartar un biaix.** Amb la mateixa deglució de partida (Q3 = 3): AUC 0,718 en bulbars contra 0,694 en no bulbars (diferència +0,024 [−0,060, +0,107]; l'IC és ample i és compatible amb diferències en tots dos sentits). El 71% de les visites bulbars ja són a Q3 = 3, contra el 25% de les no bulbars, i el mes exacte del pas de 3 a 2 és difícil de predir per a tothom. Una bona part de la caiguda global (0,754 contra 0,858; −0,104 [−0,169, −0,044]) s'explica per això.
- On sí que hi ha diferència: amb Q3 = 4, 0,691 contra 0,804 (−0,113 [−0,239, −0,001]; només 28 casos bulbars).
- **Calibratge:** a la necessitat, el risc dels bulbars queda curt (28,8% predit contra 32,9% observat). A la gastrostomia, calibratge mitjà raonable en validació interna (22,4% contra 23,8%; AUC 0,811 contra 0,893 en no bulbars).
- **8 estratègies provades** (recalibratge, especialista, duplicació, mescla; i quatre «experts» dins del model de cinc estats). Cap no millora de manera clara la discriminació. El recalibratge ajusta millor el risc mitjà (ECE 0,049 → 0,033, IC amb el zero) però només per a un horitzó. En procediments, dues correccions redueixen la pèrdua mensual en les cinc particions, sense guany en AUC. **Decisió: es manté el model**; la fitxa avisa en els pacients bulbars.
- **9a estratègia: historial de la deglució** (exp13, `results/exp13_bulbar_q3/`, validació creuada, 45 + 6 variables: mesos al nivell actual de Q3, mesos des de Q3 ≤ 3, pendent de Q3 a 120 dies, pendents de parla i salivació, punts bulbars perduts). Cap canvi: bulbars, deglució ≤2 a 6 m 0,771 → 0,772 (+0,000 [−0,007, +0,008]); bulbars amb Q3 = 3, 0,727 → 0,728; gastrostomia en bulbars 0,817 → 0,818 (+0,001 [−0,001, +0,003]); global igual. **Lectura:** amb aquestes dades, afegir l'historial no ha millorat la predicció del pas de 3 a 2. Hipòtesi (no demostrada): falta un senyal nou, i per això proposem la veu.
- **5 famílies de models en bulbars** (exp14, `results/exp14_bulbar_families/`, validació creuada, mateixes visites; logística, bosc aleatori, HistGBM, LightGBM, MLP, cadascuna amb tots els pacients i només amb bulbars). Deglució ≤2 a 6 m en bulbars: l'app 0,771; la millor alternativa, LightGBM, 0,764 (−0,008 [−0,036, +0,017]); la xarxa neuronal 0,721 (−0,050). **Entrenar només amb bulbars és sempre pitjor** (−0,04 a −0,09, IC sense el zero): hi ha massa pocs pacients. Gastrostomia en bulbars: totes empatades (de −0,018 a +0,005, IC amb el zero; l'app 0,817).

## O. Utilitat clínica i ablació (company, 12/12, validació creuada, sense tocar el test)
Font: `validació/corbes_decisio/` i `validació/ablacions/`. Model de cinc estats de l'app, 45 variables, camps de l'API.
- **Corbes de decisió:** a 6 mesos, el benefici net del model supera valorar tothom i no valorar ningú en tots els llindars del 5 al 50%, per a les quatre fites. Al 15%: gastrostomia +3,49 [3,04–3,90] encerts nets per 100 visites (valorar tothom −8,60), VNI +3,57 (−6,21), deglució ≤2 +6,14 (−3,41), CV <50% +8,70 (−1,39). Excepcions: a 3 mesos, a la deglució, negatiu als llindars ≥47% (API); a 6 mesos, a la VNI amb els camps de la demo, al 50% l'IC toca el zero.
- **Ablació (gastrostomia a 6 m):** complet 0,906; sense Q3 i derivades 0,897 (−0,0085 [−0,011, −0,006]); sense espirometria 0,902; sense bloc bulbar 0,836; sense bulbar ni respiratori 0,785. Sense espirometria, la CV <50% cau de 0,908 a 0,768 (**reentrenant** el model; és diferent de l'exp9, 0,678, que és el model de sempre amb pacients sense espirometria).

## P. En paraules de consulta: temps d'avís (exp15, test reservat i validació creuada)
Font: `results/exp15_temps_guanyat/test/` (test, avaluació declarada i feta una sola vegada el 13/12, autoritzada per en Marcel) i `results/exp15_temps_guanyat/metriques.tsv` (validació creuada, abans). Script: `experiments/exp15_temps_guanyat.py`. Model de l'app (cinc estats, 45 variables), objectiu **procediment** (gastrostomia o VNI deduïdes de l'ALSFRS-R; no és la necessitat clínica), comptant només els pacients que tenen la fita **com a primera fita** (qui té VNI i després gastrostomia no compta a la gastrostomia). Avís = risc a 6 m ≥15% (llindar de les corbes de decisió). L'antelació és el temps des de la primera visita que avisa fins a la fita; amb visites cada ~3 mesos, és una estimació prudent. Xifres del **test**; entre parèntesis, la validació creuada. Les medianes compten com a 0 els pacients en què no avisa (va en contra del model).
- **Correcció (13/12, la va trobar el company):** la primera versió comptava com a «alhora» els pacients en què no avisava cap dels dos, i a la web sortia «abans o alhora en el 98%». El correcte és **80%**. Les xifres del test s'han corregit amb identitats sobre els agregats ja escrits, sense tornar a llegir el test (`--corregeix-test`, `test/metriques_corregides.tsv`); la validació creuada s'ha tornat a calcular.
- **Gastrostomia** (221 pacients amb la fita): avisa el 80% (78%), de mediana **3,0 mesos abans** [2,4–3,6] (2,5); 50% amb ≥3 mesos. La deglució ≤2 es veu abans en el 63% (mediana 1,0 mesos). Contra la deglució ≤2: el model avisa abans en el 38% (33%), alhora en el 41% (43%), més tard o només la deglució en el 2% (5%), i **cap dels dos en el 19%** (19%). **Abans o alhora: 80%** (77%). La mediana del guany aparellat és 0: no dir que «guanya X mesos» a la deglució.
- **VNI** (266 pacients): avisa el 78% (73%), de mediana **2,9 mesos abans** [2,4–3,4] (2,4); 49% amb ≥3 mesos. La CV <50% només es veu abans en el 13% (16%). El model avisa abans que la CV <50% en el **77%** (68%), amb un guany aparellat de mediana **2,7 mesos** [2,3–3,2] (2,2). **Matís:** la CV <50% és un llindar tardà (les guies plantegen la VNI abans, amb símptomes o altres proves) i un pacient sense espirometria compta com que la CV no avisa, cosa que afavoreix el model. Presentar-ho com «contra esperar la CV <50%», no com a guany sobre la pràctica clínica.
- **Per visita, a 6 m:** VPP 41% (gastrostomia) i 36% (VNI); VPN 96,5% i 94,9%. Avisen el 17% i el 21% de les visites.
- **Falses alarmes:** dels 399 pacients del test seguits ≥12 mesos sense cap fita, el 12% (15%) reben algun avís de gastrostomia i el 22% (21%) de VNI.
- Altres llindars (test): al 10%, 4,0 mesos (89% avisats) i 3,7 mesos (86%), amb més falses alarmes (21% i 32%); al 20%, 2,0 i 1,6 mesos.
- **AUC en paraules:** 0,917 = en 92 de cada 100 parelles (un pacient amb la fita en 6 m i un sense), el model dona més risc al primer.
- Els «3,5 encerts nets per cada 100 visites» de la web surten de les corbes de decisió, que són de **validació creuada** (bloc O), no del test.

## H. Veu (VOC-ALS, 102 persones amb ELA, 18 amb Q3 ≤ 2)
- V0: AUC 0,808, p = 0,0099 amb 100 permutacions que repeteixen tot el pipeline (`results/audit/voice.tsv`).
- Mesures Praat de l'Excel de VOC-ALS: 0,670 (`results/voice/voice_ablation_cv.csv`, logística).
- Prova d'estrès simulada (`results/audio_stress/comparison.tsv`), V0 / V5: sala amb ressò 0,630 / 0,826; soroll agut (banda) 0,625 / 0,802; mòbil 0,581 / 0,814.
- V5 (el de l'app, entrenat amb soroll): 0,815 net; 0,814 amb so de mòbil simulat, on V0 cau a 0,581 (`results/audio_stress/comparison.tsv`). V5 es va triar entre 7 variants: l'AUC té un lleuger optimisme de selecció.
- És transversal: estima la deglució d'avui, no prediu quan arribarà la gastrostomia. Ni VOC-ALS ni PRO-ACT es poden enllaçar.
- **Alerta de veu:** regla hipotètica, no validada longitudinalment. Regla de l'app des del 12/12 al vespre, basada en dades: 2 gravacions de pràctica; referència = mitjana de la 3a–5a; límit = referència + **MDC95 (0,32)**; **canvi** = l'última per sobre del límit, **alerta** = les dues últimes per sobre; **no comparable** si baixa més d'un MDC95 o té mala qualitat; puntuació ≥**0,14** = zona de risc (informativa). Abans era: mitjana + 2 DE, ≥0,40 i salt >0,12.
- **Llindars a partir de dades (12/12, APLICATS a l'app).** Font: `results/veu_llindars/resum.txt`, `llindars.csv`, `mdc.csv`. Script: `python -m experiments.veu_llindars`.
  - Prediccions fora de fold del model de l'app (V5): AUC 0,815 [0,679–0,924]. Per a una sensibilitat ≥80%, el llindar és **0,14**: sensibilitat 83% (15/18) [65–100%], especificitat 65% [55–76%]. L'IC del llindar és 0,12–0,26. El 0,40 actual té sensibilitat 39% [17–63%] i especificitat 98% [94–100%].
  - Variabilitat dins de la persona entre 4 re-gravacions **simulades** (original, sala, soroll >4,2 kHz i telèfon amb l'ajust de banda de l'app): SEM 0,114, **MDC95 = 1,96·√2·SEM = 0,32** [0,27–0,36], ICC 0,60. És més gran amb Q3 ≤2 (SEM 0,18) que amb Q3 >2 (0,09). No és test-retest real: la variabilitat entre dies serà més gran.
  - Només per soroll, sense cap canvi real, la regla actual (ref + 2·DE) supera el límit en el 18,4% de les gravacions, i la baixada >0,12 marca com a no comparables el 4,7%. Amb límit = ref + MDC95 i baixada > MDC95: 3,9% i 1,0%.
  - Referències (DOI facilitats per l'equip): Stipancic 2018 (10.1044/2018_JSLHR-S-17-0366), Stegmann 2024 (10.1080/21678421.2024.2371986), Stegmann 2020 (10.1159/000511671), Tabor Gray 2023 (10.1044/2022_JSLHR-22-00522), Motta 2026 (10.1007/s10072-026-09076-3), Burke 2026 (10.2196/85142).

## I. Criteris clínics: com citar-los
- **Guia EAN 2024 (Van Damme):** parlar de la gastrostomia aviat i periòdicament; si hi ha insuficiència respiratòria, primer la VNI i la gastrostomia amb la VNI establerta; VNI per a tothom amb símptomes, signes o proves d'insuficiència respiratòria. **No dona cap llindar numèric** (ni de CV ni de pes).
- **CV <50%:** criteri clàssic de la literatura (Lizio 2026 cita "FVC 50–60%"). No l'atribuïu a l'EAN.
- **Pèrdua de pes:** ProGas 2015 (mortalitat a 30 dies del 4%; una pèrdua de pes >10% multiplica per 10,7 les odds de morir) suggereix que un llindar del ~5% seria més adequat que el del 10%.
- **Etiquetes:** gastrostomia = ítem 3 ≤ 1 o 5b; VNI = ítem 12 ≤ 3. Són les mateixes que les de les diapositives del repte. Segons la guia de puntuació harmonitzada, Q3 = 1 vol dir "no pot mantenir el pes per via oral, porti sonda o no", així que l'etiqueta de procediment també recull necessitat.
- **PRECISION-ALS (Caravaca 2025):** la proporció de pacients amb VNI varia del 8,5% al 49,6% segons el centre, amb la mateixa CV en començar-la. L'esdeveniment registrat barreja malaltia i pràctica: per això separem necessitat i procediment.
