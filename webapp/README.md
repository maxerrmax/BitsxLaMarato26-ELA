# Alè · app web

Prototip amb dos rols:
- **Professional:** agenda, pacients ordenats per prioritat i fitxa amb el risc de nutrició i respiració, l'ordre més probable, la probabilitat de tots dos esdeveniments, la trajectòria a cada visita, l'explicació del risc (per què aquest risc i què ha canviat des de la visita anterior) i les alertes de veu.
- **Pacient o família:** visites i gravació de veu guiada des de casa.

## Executar (des de l'arrel del repo)

```bash
pip install fastapi uvicorn python-multipart
uvicorn webapp.server:app --reload
```

Obre http://127.0.0.1:8000. Genera el paquet clínic amb `python -m experiments.export_app --sense-analitiques` i reinicia el servidor. L’API prioritza `data_proc/models/app/clinical_form.joblib` (45 variables) i també admet el paquet anterior `clinical.joblib` (53). Per a la veu, genera `voice_aug.joblib` amb `python -m experiments.voice_local`. El mode de demostració utilitza casos sintètics. Si falla una petició al model connectat, la fitxa indica que la predicció és temporalment indisponible.

La comparació dels dos paquets es reprodueix amb `python -m experiments.anticipacio_app`. Els resultats agregats són a `results/anticipacio_app/`. La fitxa consulta els decils del model actiu segons els camps disponibles. El rang resumeix la incidència observada en grups de visites de PRO-ACT. L’escenari de la demo simula l’absència de camps sobre visites històriques.

## Decisions de disseny

- **Un sol model per a totes les xifres:** el multiestat de cinc estats. Per construcció, P(tots dos) mai supera P(algun primer esdeveniment).
- **Una sola via de variables:** `inference.visit_features`, que reutilitza el codi d'entrenament.
- **La mort només surt a la vista professional**, amagada per defecte, perquè depèn molt del seguiment (vegeu `results/sensibilitat_censura`).
- **Conversa amb la família** (botó 👪 a la fitxa). Mostra el mateix model en llenguatge planer: una matriu de 100 persones (nutrició primer, respiració primer, cap dels dos en un any) i els missatges de la guia EAN 2024. No mostra la mort ni la puntuació de veu, i està pensada per fer-la servir a la consulta amb el professional al costat.
- **Avisos de qualitat de la veu:** `wideband_input` només informa que la freqüència de mostreig és >8 kHz (tots els navegadors graven a 44,1–48 kHz). No compta com a problema de qualitat i no fa la gravació "no comparable". Cada fitxer pujat té un límit de 20 MiB.
- **L'ordre només es mostra si el risc conjunt és ≥10%.**
- **Alerta de veu** (compara el pacient amb ell mateix; el pacient no veu la puntuació):
  - Les 2 primeres gravacions són de pràctica (efecte d'aprenentatge en proves de parla repetides; Burke 2026, doi:10.2196/85142). La referència és la mitjana de la 3a–5a gravació vàlida; límit = referència + MDC95 (0,32). MDC95 = 1,96·√2·SEM (Stipancic 2018, doi:10.1044/2018_JSLHR-S-17-0366), amb el SEM de la puntuació entre re-gravacions simulades de VOC-ALS (`results/veu_llindars/`, `python -m experiments.veu_llindars`).
  - Gravació **no comparable** si té avisos de qualitat en ≥2 tasques o baixa més d'un MDC95 (0,32) respecte a la mediana de les 3 anteriors. No compta per a la regla i es marca perquè el metge l'escolti.
  - **Canvi** si l'última gravació vàlida supera el límit; **alerta** si les dues últimes el superen (canvi confirmat). A part, una puntuació ≥0,14 es mostra com a zona de risc (sensibilitat 80%, especificitat 65% per a Q3 ≤2 a VOC-ALS), sense disparar l'alerta.
  - L'alerta es manté fins que el metge la revisa (`Revisada` o `Avançar visita`); la revisió es guarda al servidor.
  - Els llindars ja surten de dades (MDC95 0,32 i zona de risc 0,14; bloc H de `results/xifres_presentacio.md`), però **s'han de recalibrar amb gravacions reals repetides**. L'MDC ve de re-gravacions simulades (la mateixa veu amb soroll), no de la mateixa persona en dies diferents, i el 0,14 surt de 18 positius. Cal un estudi test-retest (2–3 gravacions per persona en dies propers, sense canvi clínic) per tornar a calcular el SEM. A més, la regla completa no s'ha validat longitudinalment.
- **Explicabilitat** (`POST /api/explain`, motor `src/interpretabilitat.py`, [docs/interpretabilitat.md](../docs/interpretabilitat.md)): valors d'Owen exactes sobre la probabilitat a 12 mesos del mateix model de cinc estats, per grups clínics (deglució, parla i salivació, funció motora, respiració, capacitat vital, pes, constants, perfil, temps). Dues vistes: *per què aquest risc* (respecte d'un pacient de referència amb les medianes de PRO-ACT) i *què ha canviat* (respecte de la visita anterior). Les barres sumen exactament la diferència; són associacions del model, no causes. El càlcul triga uns segons i el servidor el desa en memòria. En mode demostració (sense models) es mostren contribucions il·lustratives.
- **Gravació guiada:** compte enrere fins al mínim (5 s per a les vocals, 3 s per al pa-ta-ka), comptat amb les mostres gravades. No s'atura sola al mínim, perquè la durada de la vocal sostinguda és informació per al model; s'atura sola als 30 s. No fa cap so, perquè quedaria dins la gravació.
- **Àudios:** el servidor guarda les 8 gravacions i la puntuació de cada sessió a `data_proc/app_store/voice/<pacient>/<sessió>/` (ignorat pel git). El metge les pot escoltar des de la fitxa i des de qualsevol dispositiu. **Sense contrasenya encara:** si obriu un túnel públic, qualsevol persona amb l'enllaç les pot escoltar.
- **Pacients sintètics.** No hi poseu dades reals de pacients en una demostració.
