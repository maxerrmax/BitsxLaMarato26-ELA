# CLAUDE.md · Repte 1 Gastrostomia en l'ELA (bitsxLaMarató 2026)

Respon en **català**. Presentació al jurat: **13/12/2026**. L'equip vol guanyar: prioritza que tot funcioni i que cada xifra sigui defensable.

**Llegeix primer `AGENTS.md`**: hi ha l'objectiu, les regles de dades, el pipeline i els resultats establerts. Aquest fitxer només hi afegeix l'estat del 12/12 i la feina pendent.

## Regles que no es poden saltar (resum d'`AGENTS.md`)
- **Dades de pacients** (`data/`, `data_proc/`, `.xlsx`, `.wav`, `.joblib`, CSV per pacient): no s'obren, no s'imprimeixen i no van al git. Només es mostren agregats. `.claude/settings.json` ja bloqueja la lectura d'aquestes rutes: no hi busquis cap via alternativa.
- **Test intocable.** Totes les decisions es prenen amb la validació creuada de l'entrenament, amb partició per pacient.
- **No facis `git commit` ni `push`** si en Marcel no t'ho demana explícitament.
- **MareNostrum:** `ssh mn5` amb clau. No demanis ni escriguis mai cap contrasenya.
- **Abans de tocar res, fes `git status` i `git diff`.** Hi ha fitxers que el company i el Codex han modificat avui (per exemple `src/inference.py`, `experiments/exp6_states.py` i `experiments/anticipacio_app.py`). No sobreescriguis canvis d'altres sense preguntar.

## Estat a 12/12
- **Model clínic de l'app.** És el multiestat de 5 estats: cap esdeveniment, nutrició primer, respiració primer, tots dos i mort (`src/state_inference.py`), amb 53 variables (BASE a `experiments/exp5_bulbar.py`); a l'app, la versió de 45 sense analítiques (FORM a `experiments/anticipacio_app.py`). `src/inference.py::predict` fa servir el multiestat per a totes les xifres, de manera que P(tots dos) mai supera P(algun primer esdeveniment). Hi ha un test: `tests/test_states_coherence.py`.
- **Sensibilitat a la censura** (`experiments/sens_censura.py` → `results/sensibilitat_censura/`):
  - Censurar els intervals que se solapen infla l'AUC de l'ordre unes 0,03 (proc 0,881 → 0,853 amb el criteri del punt mig).
  - La proporció de "mort primer" depèn del marge de seguiment (0–15%), així que no és identificable i no s'ensenya a les famílies.
- **App web nova** (`webapp/`: FastAPI `server.py` + `index.html`). Substitueix el Streamlit (`src/app.py`) per a la demo, però el Streamlit es manté.
  - **Metge:** agenda, llista prioritzada, fitxa amb les corbes de risc, l'ordre, el risc de tots dos esdeveniments, la trajectòria, l'explicació d'Owen del company (per què aquest risc i què ha canviat; "associacions, no causes") i el seguiment de veu amb els àudios.
  - **Pacient:** gravació guiada de 8 tasques, amb compte enrere fins al mínim (5 s per a les vocals, 3 s per al pa-ta-ka). No s'atura sola al mínim, perquè la durada de la vocal és una variable del model.
  - **Àudios:** el servidor els guarda a `data_proc/app_store/voice/<pacient>/<sessió>/`, una carpeta que el git ignora.
  - **Alerta de veu:** les 2 primeres gravacions són de pràctica; la referència és la 3a–5a; límit = referència + MDC95 (0,32); les gravacions no comparables (baixada > MDC95 o mala qualitat) queden fora; l'alerta es manté fins que el metge la revisa. Els detalls i les referències són a `webapp/README.md` i a la pestanya "Com funciona el model".
  - **Provada amb els models reals (12/12 a la tarda):** les 30 prediccions de l'API són monòtones, P(tots dos) ≤ suma, no hi ha errors a la consola i el circuit de veu (pujar, historial, escoltar) funciona.

## Estat a 12/12 (tarda, després de la sessió de Claude)
- **Paquet actiu de l'app: `clinical_form.joblib`, 45 variables (sense les 8 analítiques).** `inf._load('clinical')` el prioritza. Treure les analítiques no costa res (`results/anticipacio_app/`).
- **Xifres oficials:** `results/xifres_presentacio.md` és l'única font per a les diapositives.
- **Afinament (exp7, MN5):** 36 configuracions, triades amb els folds 0–2 i confirmades amb els 3–4. No hi ha millora, i es manté la configuració (`results/exp7_tuning/`).
- **Lizio 2026 (exp8, MN5):** sobre les mateixes visites, la discriminació és equivalent (0,887 contra 0,879) i el calibratge molt millor (ECE 0,010 contra 0,093) (`results/exp8_lizio/`).
- **Correccions:**
  - `wideband_input` feia que totes les gravacions reals fossin "no comparables". Ara és informatiu (`webapp/server.py`).
  - Hi ha un límit de 20 MiB per fitxer de veu.
  - La guia EAN ja no s'hi cita com a font del llindar de CV del 50%, perquè no el dona.
  - El calibratge de la fitxa mostra nutrició i respiració.
- **Nou:** botó "Conversa amb la família" a la fitxa (matriu de 100 persones, sense mort).
- **MN5:** les còpies del codi són a `~/BitsxLaMarato26-ELA/exp7_1441` (amb `data_proc` enllaçat). La QoS `gp_debug` només admet 1 feina alhora: per a moltes configuracions, un sol node amb `xargs -P` (`run_exp7_par.sh`). MN5 té XGBoost 2.0.3 i el portàtil 3.1.2: les xifres de l'app es calculen al portàtil.

## Estat a 12/12 (vespre)
- **Explicabilitat del company integrada** (push `bfe8de1`, `9c1de42`): `src/interpretabilitat.py` explica ara el model de cinc estats (paritat exacta amb `predict`). A l'app, `POST /api/explain` i a la fitxa, "Per què aquest risc" i "Què ha canviat des de la visita anterior". Els exemples, figures i PDF s'han regenerat. La comparació de mètodes de `results/interpretabilitat/*.csv` es manté amb el model de primer esdeveniment, com la va fer el company.
- **Robustesa (exp9, local):** l'app guanya el Cox per causa en totes les mètriques (IC sense el zero); aguanta una població com PRECISION-ALS; sense espirometria, la necessitat respiratòria cau a 0,678 (l'app ja no la prediu sense CV). Xifres al bloc J de `results/xifres_presentacio.md`.
- **Test del model de l'app (exp10): FET el 12/12, una sola vegada, autoritzat per en Marcel.** No es torna a executar (el fitxer de declaració ho impedeix). Procediment 0,917/0,858, necessitat 0,863/0,911, ben calibrat; punt feble: inici bulbar a necessitat (0,667). Bloc K de `results/xifres_presentacio.md`.
- **"En qualsevol ordre" i R1/R2 (exp11, local, CV):** P(gastrostomia/VNI en 12 m, primer o segon) surt del model de 5 estats (`predict_states(..., ever=True)`; `any_order` a `predict`, `any` a `/api/predict`, a la fitxa). Ben calibrat (gastrostomia 16,9% contra 17,3%). Sense R1/R2, la VNI perd 0,015 i la resta igual: no hi ha fuga. Bloc L.
- **Alerta de veu basada en dades (APLICADA, `webapp/index.html`):** límit = referència + MDC95 0,32 (Stipancic 2018; SEM entre re-gravacions simulades, `experiments/veu_llindars.py`). Canvi = 1 gravació per sobre; alerta = 2 seguides. No comparable = baixada > MDC95. Zona de risc ≥0,14 (sensibilitat 80%), només informativa. Les dades sintètiques de la Montse R. s'han ajustat perquè l'alerta es vegi. Bloc H.
- **Models separats contra 5 estats (exp12, local, CV):** empat a les mateixes visites (Δ ≤ 0,007), però es contradirien un 10–31% de les visites, així que abans de la primera fita només hi ha el de 5 estats. Quan ja consta una fita, l'app fa servir el model separat de l'altra (`single_form.joblib`, creat amb `python -m experiments.export_app --separats`; `next` a `predict` i a l'API). Gastrostomia després de la VNI 0,83, VNI després de la gastrostomia 0,75. Bloc M.
- **Guia fàcil:** `docs/Guia_facil_ELA.pdf` (`python -m experiments.guia_facil_pdf`). Correccions al resum del company: `docs/correccions_resum.md`.
- 43 tests (`python -m unittest discover -s tests`).

## Estat a 12/12 (nit): app
- **Model tancat.** No es toca més: només l'app.
- **App nova** (`webapp/index.html` + `webapp/static/funcions.js` + endpoints nous a `webapp/server.py`; detalls a `webapp/README.md`):
  - Metge: safata **Entre visites**, **informe de visita** i **Com funciona** en format visual, amb els detalls plegats.
  - Pacient: pestanyes **Com estàs** (check-in setmanal), **Veu**, **La meva veu** (banc de veu) i **Dubtes** (respostes escrites a partir de fonts publicades i citades, sense IA generativa; prototip, sense revisió clínica).
- **Check-in:** entra al model com una visita de casa sense espirometria. El canvi de risc es compara amb el mateix dia "si no hagués canviat res", perquè afegir una visita ja mou el risc per si sola (Jordi 68% → 65%). L'ortopnea sola gairebé no mou la VNI (quadra amb l'ablació R1/R2).
- **El meu espai** (pacient): temes per a la propera visita, propers passos compartits pel metge des de l'informe (sense xifres de risc) i el que ha fet. Res que li ensenyi com empitjora.
- **Check-in pregunta a pregunta** (una per pantalla, resum final) i **guia de benvinguda** que il·lumina cada botó el primer cop (es repeteix amb «Guia»).
- **Accessibilitat (ELA avançada):** lletra gran, llegeix-m'ho (veu del navegador), **mode polsador** (escombrat amb una tecla o un toc), nota de veu en lloc d'escriure (no es transcriu) i "qui respon" (pacient o cuidador).
- **Demo:** codi d'accés opcional (`$env:ALE_PIN="…"` abans d'`uvicorn`), botó **Reiniciar la demo** (ignora el que hi havia guardat abans; no esborra res) i guió a `docs/guio_demo.md`.
- **Dades noves al servidor:** `data_proc/app_store/checkin/`, `data_proc/app_store/voicebank/` i `data_proc/app_store/notes/`, ignorades pel git. Per al pas en net de la demo, cal buidar-les també.

## Engegar l'app (PowerShell, des de l'arrel)
```powershell
pip install fastapi uvicorn python-multipart
python -m experiments.export_app --sense-analitiques   # crea data_proc\models\app\clinical_form.joblib (45 variables) si no hi és
python -m experiments.export_app --separats   # single_form.joblib: risc de la segona fita quan la primera ja consta
python -m experiments.voice_local     # model de veu (voice_aug.joblib) si no hi és
uvicorn webapp.server:app --reload    # http://127.0.0.1:8000
```
- **Micròfon:** funciona a `localhost`. Des del mòbil cal HTTPS, per exemple `cloudflared tunnel --url http://localhost:8000`.
- **Sense contrasenya:** amb el túnel obert, qualsevol persona amb l'enllaç pot escoltar els àudios. Feu servir només veus de l'equip.

## Feina pendent, per ordre
1. **Gravació real des del mòbil o el portàtil** (ha de ser una persona de l'equip): enviar-la des de la vista de pacient i comprovar que el metge la veu i la pot escoltar.
2. **Pas en net per a la demo:** buidar `data_proc\app_store\` (ho ha de decidir l'equip: hi pot haver gravacions vostres) i reiniciar el servidor. Com a mínim, esborreu `data_proc\app_store\voice\zz_prova` (2 sessions sintètiques de prova de Claude; no surten a l'app). Els agents no poden esborrar dins de `data_proc`.
3. **Tests:** `python -m unittest discover -s tests` (pytest no hi és instal·lat) i `python -m experiments.check_app`. A 12/12 tots dos passen.

## Com treballar
- Ensenya les ordres que executes i resumeix els resultats amb xifres i el fitxer d'on surten.
- Canvis petits, i comprovats executant-los.
- No canviïs els llindars de l'alerta de veu ni les mètriques reportades sense dir-ho: són decisions de l'equip i surten a la presentació.
- La recerca bibliogràfica i la presentació es fan en un altre xat. Aquí, el codi i les execucions.
