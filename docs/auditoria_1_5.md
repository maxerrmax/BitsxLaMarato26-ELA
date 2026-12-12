# Auditoria de veu i sensibilitat dels models

## Què es pot afirmar

El model de veu triat és una logística L2 amb 54 variables DSP. Estima la presència contemporània de Q3 ≤ 3 entre participants amb ELA de VOC-ALS. El model de PRO-ACT estima la incidència acumulada a partir de cada visita elegible en pacients d'assaig. Les etiquetes de procediment són inferides. Els objectius de necessitat empren llindars funcionals. Cap cohort valida externament l'altra.

El temps zero de cada predicció és la visita ALSFRS corresponent. Els landmarks se separen almenys 60 dies i arriben fins als 24 mesos des de la primera visita. S'exclouen els casos prevalents i els que no tenen seguiment elegible segons l'objectiu. El punt mig de l'interval aproxima la data de l'esdeveniment. Els resultats per visita donen més pes als pacients amb més visites elegibles. L'AUC del repositori compara casos abans de l'horitzó amb controls encara lliures d'esdeveniments. No corregeix la censura mitjançant ponderació. L'ECE compara prediccions i incidència d'Aalen–Johansen per decils.

## Veu

S'ha revisat el codi del company a MN5 i la versió d'origin/main a `706e50e`. L'extractor local parteix de la mateixa font i fixa SciPy per reproduir el processament de MN5. Els dos scripts històrics es poden consultar sense executar-los amb `git show 706e50e:experiments/exp4_voice_benchmark_cv.py` i `git show 706e50e:src/train_voice.py`. El segon obriria el test al pont original.

- `prepare_dataframe` elimina columnes totalment buides abans de dividir. L'extracció és per persona, amb imputació i estandardització ajustades dins de cada partició. No s'ha identificat cap ús directe de Q3 com a predictor acústic. La variable `mpt_to_age_ratio` incorpora l'edat al bloc anunciat com a veu.
- `_select_best_row` tria el màxim sobre les mateixes particions que es publiquen. Per objectiu hi ha quatre blocs, 30 logístiques i 16 boscos per bloc. La permutació històrica fixa el guanyador. A `_fit_cv_task` les prediccions emprades per triar hiperparàmetres també es fan servir per estimar l'error OOF. El codi fixa FVC < 70 i no acredita una decisió prèvia. Es conserva com a anàlisi exploratòria.
- La reproducció del guanyador històric usa la configuració publicada. L'anàlisi principal restringeix la família a L2, amb 6 valors de C, 4 folds interns i 5 folds externs repetits 5 vegades. Cada permutació refà tot aquest procediment principal. El valor p no corregeix la cerca històrica dels 184 candidats ni la multiplicitat d'objectius.
- La comparació de les extraccions amb C = 0,3 empra la mitjana de 10 AUC obtingudes agrupant les prediccions externes de 5 folds. El valor històric DSP és una mitjana de 25 AUC calculades per fold. L'IC de Praat s'ha alineat amb l'estimador central. Tots els IC de veu són condicionals a les prediccions ja calculades.
- DSP54 exclou MPT, MPT/edat i recompte. DSP44 elimina també derivats del MPT, fraccions i pendents d'energia. Aquesta sensibilitat no descarta altres efectes de segmentació. El model per a bulbar3 és una regressió ridge niuada que només serveix per estimar l'error de la simulació.

Des de l'arrel en PowerShell, amb les dependències de `requirements.txt` i els àudios descomprimits a `data/`, es pot reproduir la part local així.

```powershell
$wavDir = (Get-ChildItem data -Recurse -Filter *.wav | Select-Object -First 1).DirectoryName
python src/voice_features.py --vocals-dir $wavDir --xlsx-path data/VOC-ALS.xlsx --n-jobs 2
python -m experiments.audit_voice_q3 praat_local --jobs 5
python -m experiments.audit_voice_q3 freeze
```

El paquet de cribratge queda a `data_proc/models/voice_dsp54.joblib`. La versió Praat de `src/04_veu.py` només intervé en la reproducció. L'arxiu comprimit de MN5 va donar un error de final de fitxer. Per això Praat s'executa amb els WAV locals i DSP a MN5 amb la memòria cau prèvia. No cal transferir àudios.

## PRO-ACT i Slurm

En una instal·lació nova amb els CSV originals, `python src/01_etiquetes.py data/2026_07_28_PROACT_ALL_FORMS --nomes-taules` i `python src/01b_split_pacients.py data/2026_07_28_PROACT_ALL_FORMS --nomes-taules` recreen els fitxers privats. No regenerar una partició existent per seleccionar models. El SHA-256 del fitxer de particions amb finals de línia Windows coincideix entre local i MN5.

S'ha treballat a `~/BitsxLaMarato26-ELA/audit_1212`, amb enllaç `data_proc` a la carpeta privada original, codi a `src/` i `experiments/` i sortides pròpies a `logs/` i `results/`. L'script de Slurm carrega Python 3.12.1 amb Intel i MKL i fa servir 20 CPU de `gpp` amb `gp_debug`. L'entorn de càlcul té scikit-learn 1.4.2 i XGBoost 2.0.3. Per reproduir les anàlisis de validació cal esperar que cada pas acabi amb èxit abans del següent.

```bash
sbatch experiments/audit_mn5.sh veu
sbatch experiments/audit_mn5.sh durada
sbatch experiments/audit_mn5.sh pont
sbatch experiments/audit_mn5.sh mort
sbatch experiments/audit_mn5.sh bulbar
```

El pont compara dos XGBoost de gastrostomia amb els mateixos folds, sense ítems ni derivats bulbars, i afegint únicament bulbar3 al segon. Es manté l'inici bulbar com a antecedent. El soroll simulat és normal i constant dins del pacient en cada rèplica, amb truncament de l'escala. La fracció és el guany d'AUC respecte al model sense l'estat bulbar dividit pel guany amb bulbar3 mesurat. Una fracció negativa indica que emprar el valor simulat empitjoraria l'AUC. L'error real podria dependre de la gravetat i del dispositiu.

La simplificació de les tres variables d'assaig s'ha declarat abans d'avaluar. S'ha executat **una vegada** el mode `final` de l'script Slurm, entre pont i mort, mitjançant `src.train_final --avaluacio-final`. El marcador `avaluacio_declarada.txt` evita repetir-lo al mateix directori. El test ja s'havia utilitzat per al paquet històric. Les sensibilitats posteriors només empren entrenament i no modifiquen el paquet final.

El paquet complet queda a MN5, dins de `data_proc/models/audit_1212/final_models.joblib`. Per no transferir models, el paquet del tauler es reajusta localment només amb entrenament i conté els sis models conjunts i els quatre monotònics necessaris. Les versions locals de scikit-learn i XGBoost poden produir diferències numèriques. Les mètriques publicades corresponen a MN5.

```powershell
python -m src.train_final --app-only --n-jobs 3
python -m experiments.check_app
streamlit run src/app.py
```

La prova de mortalitat canvia només les files on guanya una mort posterior a l'última ALSFRS i manté el mínim d'un dia del repositori. La censura pot ser informativa. En el subgrup bulbar s'ajusten intercept i pendent amb prediccions internes, sense incloure cap pacient del fold extern. Els pesos de censura assumeixen censura independent. Els intervals estan agrupats per pacient i no inclouen la variació d'un reentrenament complet.

La figura de presentació es regenera amb `python -m experiments.audit_figure` a partir dels agregats de veu i del pont.
