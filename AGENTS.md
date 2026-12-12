# Context per a l'agent: Repte 1 · Gastrostomia en l'ELA (bitsxLaMarató 2026)

## Objectiu
Hackathon bitsxLaMarató 2026 (FIB-UPC). Repte 1, presentat pel Dr. Alejandro Caravaca Puchades (IDIBELL/Bellvitge). Presentació el 13/12.
Per a cada pacient i a cada visita cal predir **quan arribaran els problemes de nutrició** (gastrostomia) i **si la respiració (VNI) es deteriorarà abans**. Les dues coses es tracten com a riscos competitius, juntament amb la mort, i el resultat s'explica en un tauler.
El jurat és molt crític amb els biaixos. Es fixarà en: el temps zero, qui falta a les dades, la censura i els riscos competitius, si prediem necessitat o decisió, les fuites i la partició per pacient, i el calibratge i si el model funcionaria fora de PRO-ACT.

## Regles que no es poden saltar
1. **Dades de pacients:** `data/` i `data_proc/`, els `.xlsx`, els `.wav`, els `.joblib` i qualsevol CSV per pacient **no surten mai de l'ordinador o de MareNostrum, ni van al git**. No facis mai `cat`, `head` ni `print` de files de pacients: només s'imprimeixen agregats (recomptes, mètriques, figures).
2. **Test intocable:** la partició és per pacient (`src/01b_split_pacients.py`, llavor 42): 7.800 pacients d'entrenament en 5 folds i 1.951 de test. Totes les decisions (variables, hiperparàmetres, llindars, selecció de característiques) es prenen **només amb la validació creuada dins de l'entrenament**. El test només es fa servir per a una avaluació final declarada.
3. **No facis commit ni push** si no t'ho demanen explícitament.
4. Cap resultat sense el fitxer que el genera. Cada xifra ha de sortir d'un script del repo que es pugui tornar a executar.

## Estructura del repo i pipeline
- `src/features_pipeline.py`: el nucli. Conté la càrrega i neteja de PRO-ACT, els landmarks (visites separades almenys 60 dies, fins a 24 mesos, només amb dades de visites ≤ L), les 61 variables del conjunt `v5_full`, el temps discret (H=12 mesos), les funcions `cif`, `auc_t`, `calib_ece_aj` (calibratge contra Aalen–Johansen) i `eval_cv_5fold`.
- `src/01_etiquetes.py` construeix les etiquetes i `src/01b_split_pacients.py` fa la partició.
  - Etiquetes de procediment: `gastro_proc` (Q5b, o Q3 ≤ 1, més dates d'esdeveniments adversos) i `vni_proc` (R3 ≤ 3 o Q10 ≤ 1).
  - Etiquetes de necessitat: `deglucio2` (Q3 ≤ 2), `pes5` (pes −5%) i `vc50` (capacitat vital FVC/SVC < 50%).
  - Models conjunts: `joint_proc` i `joint_nec`.
- `experiments/`:
  - `exp1`: ablació de variables.
  - `exp2`: famílies de models a MN5.
  - `exp3`: GRU.
  - `exp4_fuites_q3.py`: prova sense Q3 i sense variables de registre.
  - `exp4_voice_benchmark_cv.py`: veu, fet pel company.
- `src/train_final.py`: models finals (XGBoost, HistGBM monotònic, Spline GAM i Ackrivo 2019). Desa el paquet a `data_proc/models/final_models.joblib` i les mètriques a `results/final/`.
- `src/app.py` és el tauler Streamlit, que fa servir `joint_proc`/`joint_nec`, i els `hgb_mono` per a la taula de "què passaria si". Hi ha dues versions del mòdul de veu, **duplicades**:
  - `src/04_veu.py`: característiques Praat simples i logística L2 amb C fix.
  - `src/voice_features.py` + `src/train_voice.py`: les del company.

## Resultats ja establerts (no cal refer-los)
- Test, AUC a 6 mesos: gastrostomia 0,899–0,900, VNI 0,848 i model conjunt amb nutrició 0,910. La "respiració abans que la nutrició" té un AUC de 0,868 a 12 mesos. El calibratge global és bo (ECE ≈ 0,01–0,02).
- **Fuita de Q3 (validació creuada, HGB):** sense Q3, l'AUC passa de 0,889 a 0,888. Sense cap ítem bulbar, 0,850. Sense variables de registre, 0,889 (`results/experiments/exp4_fuites/`).
- **Bulbars:** AUC ≈ 0,81 contra 0,90 en els espinals. Al test, el model **subestima** lleugerament el risc (`hgb_mono` a 6 mesos: 0,26 predit contra 0,28 observat).
- **Alerta:** amb el llindar de 0,15 detecta el 84% dels pacients però salta en el 27% dels censurats. Amb 0,25, el 66% i el 17% (`results/final/plots/fig_alerta_compromis.png`).
- **Veu (`src/04_veu.py`, 102 pacients d'ELA, deglució ≤3):** dades clíniques 0,66; les 40 variables de l'excel 0,55; característiques pròpies dels `.wav` 0,74 [0,65–0,84]; clíniques + veu 0,78. Atenció: el temps de fonació té una correlació de 0,99 amb la durada de la gravació.
- **Resultats del company (cal auditar-los):** amb els `.wav`, deglució ≤3 dona AUC 0,825; correlació amb la subescala bulbar de 0,646; la mitjana de MPT de la diadococinèsia (`ddk_mpt_mean`) té una correlació de 0,567 amb la FVC%. Ha fet un test de 100 permutacions (p = 0,0099). El "pont Veu → PRO-ACT" és una **simulació** amb l'error OOF de VOC-ALS, no una validació.

## MareNostrum 5
- Connexió: `ssh mn5` (alias de `~/.ssh/config` amb clau SSH; **no demanis ni escriguis mai la contrasenya**).
- Abans de llançar res, mira com ho ha fet el company: `experiments/mn5_*.py` i els `.sh`/`sbatch` que hi hagi, l'entorn de Python, el compte i la QoS de Slurm, i les rutes de les dades a MN5.
- Els càlculs pesats van a nodes de càlcul amb `sbatch`, no al node de login. Els nodes de login no tenen accés a internet: fes servir l'entorn que ja hi ha.
- Torna a l'ordinador **només resultats agregats** (`.txt`, `.csv` de mètriques, `.png`).

## Tasques de recerca, per ordre de prioritat
1. **Auditar el mòdul de veu del company i triar-ne un de sol.**
   - Comprovar que la normalització, la selecció de característiques, la tria d'hiperparàmetres i del llindar de FVC (<70%) es fan **dins de cada fold** (validació creuada niuada). La permutació ha de repetir tot el pipeline.
   - Reproduir el 0,825 i explicar la diferència amb el 0,744 de `04_veu.py`.
   - Tornar a calcular els resultats sense les variables de durada (MPT/temps de fonació), per comprovar que no són un artefacte de com es van tallar les gravacions.
   - Donar els intervals de confiança per bootstrap. Si el 0,825 només surt després de provar moltes configuracions, s'ha de dir.
2. **Tornar a plantejar el pont Veu → PRO-ACT com una simulació.**
   - Fer una anàlisi de sensibilitat a l'error que es suposa (×1, ×1,5 i ×2 l'error OOF).
   - Redactar-ho amb prudència: "si la veu estimés l'estat bulbar amb aquest error, recuperaríem X". Mai "recupera".
3. **Models finals sense variables d'assaig.** Reentrenar sense `branca_activa`, `mesos_estudi` i `n_visites`. L'exp4 ja mostra que no es perd res amb la validació creuada. Declarar-ho com a simplificació prèvia i avaluar-ho al test una sola vegada. Actualitzar el paquet que fa servir l'app i comprovar que `src/app.py` continua funcionant.
4. **Prova de "mort abans".** Tornar a calcular el model conjunt censurant a l'última visita les morts posteriors a l'última visita ALSFRS, en lloc de comptar-les com a mort competitiva. Comparar l'AUC, l'ECE i la incidència d'Aalen–Johansen.
5. **Subgrup bulbar.** Recalibrar dins dels pacients bulbars (calibratge per intercept i pendent, amb validació creuada) i provar si hi ajuden interaccions o un model específic. Donar els resultats amb interval de confiança.
6. **Documentació.** Reescriure el `README.md` amb el pipeline real (com executar-ho, MN5, l'app i la veu) i amb les limitacions: pacients d'assaig, cap validació externa, etiquetes deduïdes, necessitat versus decisió.

## Format de cada resultat
Per a cada tasca: l'script al repo, la sortida a `results/<tasca>/` (un `.txt` amb un resum llegible, el `.csv` i, si cal, una figura `.png`) i 3–5 línies de conclusió amb les xifres i el fitxer d'on surten.
