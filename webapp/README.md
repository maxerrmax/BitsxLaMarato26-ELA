# Alè · app web

Prototip amb dos rols:
- **Professional:**
  - **Entre visites:** safata amb el que han enviat els pacients des de casa aquesta setmana, ordenada per prioritat (símptomes d'alarma, alerta de veu, ítems que empitjoren i canvi de risc), amb el motiu i les accions (obrir la fitxa, avançar la visita, marcar revisat, recordar el check-in).
  - **Fitxa amb pestanyes:** **Resum** (avisos d'una línia, titular, les 4 xifres i la corba; cap en una pantalla), **Per què** (explicació i trajectòria), **Entre visites** (check-in, veu, àudios i banc de veu) i **Visites** (taula). Les explicacions llargues són darrere d'una icona *i*.
  - Agenda, pacients ordenats per prioritat i fitxa amb el risc de nutrició i respiració, l'ordre més probable, la probabilitat de tots dos esdeveniments, la trajectòria a cada visita, l'explicació del risc (per què aquest risc i què ha canviat des de la visita anterior) i les alertes de veu.
  - **Informe de visita** (📄 a la fitxa): evolució, dades de casa, risc i punts per tractar, per copiar a la història clínica o imprimir.
  - **Com funciona:** resum visual per al metge; els detalls tècnics queden plegats.
- **Pacient o família** (pestanyes): inici amb les tasques de la setmana, **El meu espai**, **Com estàs** (check-in), gravació de veu, **La meva veu** (banc de veu) i **Dubtes**.
  - **El meu espai** no ensenya mai com empitjora el pacient ni cap xifra de risc. Té tres apartats: el que vol parlar a la propera visita (el metge ho veu a la fitxa i a l'informe), el que es va acordar (els propers passos que el metge li comparteix des de l'informe, en llenguatge planer) i el que ha fet (gravacions, check-ins i frases guardades, amb un agraïment). Es guarda a `data_proc/app_store/notes/` (`GET/POST /api/notes/{topics|plan}/{pacient}`).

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
  - **Canvi** si l'última gravació vàlida supera el límit; **alerta** si les dues últimes el superen (canvi confirmat). Si la referència és ≥0,68, el límit (≥1) no es pot superar perquè la puntuació no passa d'1: l'app mostra **«Canvi no avaluable»** en lloc d'«Estable», i manté l'avís de zona de risc i els de qualitat. A part, una puntuació ≥0,14 es mostra com a zona de risc (sensibilitat 80%, especificitat 65% per a Q3 ≤2 a VOC-ALS), sense disparar l'alerta.
  - L'alerta es manté fins que el metge la revisa (`Revisada` o `Avançar visita`); la revisió es guarda al servidor.
  - Els llindars ja surten de dades (MDC95 0,32 i zona de risc 0,14; bloc H de `results/xifres_presentacio.md`), però **s'han de recalibrar amb gravacions reals repetides**. L'MDC ve de re-gravacions simulades (la mateixa veu amb soroll), no de la mateixa persona en dies diferents, i el 0,14 surt de 18 positius. Cal un estudi test-retest (2–3 gravacions per persona en dies propers, sense canvi clínic) per tornar a calcular el SEM. A més, la regla completa no s'ha validat longitudinalment.
- **Explicabilitat** (`POST /api/explain`, motor `src/interpretabilitat.py`, [docs/interpretabilitat.md](../docs/interpretabilitat.md)): valors d'Owen exactes sobre la probabilitat a 12 mesos del mateix model de cinc estats, per grups clínics (deglució, parla i salivació, funció motora, respiració, capacitat vital, pes, constants, perfil, temps). Dues vistes: *per què aquest risc* (respecte d'un pacient de referència amb les medianes de PRO-ACT) i *què ha canviat* (respecte de la visita anterior). Les barres sumen exactament la diferència; són associacions del model, no causes. El càlcul triga uns segons i el servidor el desa en memòria. En mode demostració (sense models) es mostren contribucions il·lustratives.
- **Gravació guiada:** compte enrere fins al mínim (5 s per a les vocals, 3 s per al pa-ta-ka), comptat amb les mostres gravades. No s'atura sola al mínim, perquè la durada de la vocal sostinguda és informació per al model; s'atura sola als 30 s. No fa cap so, perquè quedaria dins la gravació.
- **Àudios:** el servidor guarda les 8 gravacions i la puntuació de cada sessió a `data_proc/app_store/voice/<pacient>/<sessió>/` (ignorat pel git). El metge les pot escoltar des de la fitxa i des de qualsevol dispositiu. **Sense contrasenya encara:** si obriu un túnel públic, qualsevol persona amb l'enllaç les pot escoltar.
- **Check-in setmanal** (`POST /api/checkin`, `GET /api/checkin/{pacient}`, `POST /api/checkin/review`; es guarda a `data_proc/app_store/checkin/`):
  - **Una pregunta per pantalla**, amb barra de progrés: tocar una opció passa a la següent, i al final hi ha un resum del que ha canviat i «Enviar».
  - Els 11 ítems de l'ALSFRS-R que fa servir el model, en llenguatge planer, el pes, tres símptomes d'alarma (ennuegar-se més, mal de cap al matí o son de dia, febre o tos amb mocs) i un missatge opcional. El formulari surt amb les respostes de l'última vegada: el pacient només canvia el que ha canviat.
  - L'ALSFRS-R autoadministrat té bona reproductibilitat (Bakker 2020, doi:10.1136/jnnp-2019-321138).
  - Cada check-in entra al model com una visita "de casa" sense espirometria (es fa servir l'última CV coneguda). Els símptomes d'alarma i el missatge no entren al model: serveixen per prioritzar.
  - **Comparació justa:** afegir una visita ja mou una mica el risc per si sola (temps transcorregut, dies des de l'espirometria; per exemple, en Jordi passa del 68% al 65% sense cap canvi). Per això el canvi es mostra respecte al mateix dia *si no hagués canviat res* (respostes i pes de l'última visita a la consulta).
  - L'ortopnea sola gairebé no mou el risc de VNI; la dispnea, sí. Quadra amb l'ablació R1/R2 (bloc L de `results/xifres_presentacio.md`).
- **Informe de visita:** plantilles, sense IA generativa. Els punts per tractar només hi surten si hi ha un motiu a les dades, i el motiu es mostra. Remeten a la guia EAN 2024 (doi:10.1111/ene.16264), Bourke 2006 (VNI, doi:10.1016/S1474-4422(05)70326-4) i Costello 2021 (banc de veu). No fixen llindars numèrics nous.
- **Banc de veu** (`POST /api/voicebank`, `GET /api/voicebank/{pacient}[/{id}]`; es guarda a `data_proc/app_store/voicebank/`): frases del pacient amb la seva veu per a un comunicador futur (message banking; Costello 2021, doi:10.1080/07434618.2021.2021554). No es puntuen ni entren a cap model. La fitxa suggereix proposar-lo quan la parla (ítem 1 ≤3) o la veu canvien, perquè convé fer-lo mentre la parla és intel·ligible (Krikheli 2026, doi:10.1080/07434618.2026.2729996).
- **Dubtes:** 12 respostes escrites a partir de fonts publicades, amb la font citada (EAN 2024, Bourke 2006, ProGas 2015, Bakker 2020, Costello 2021). La pregunta es busca per paraules clau. No és un model generatiu: si no troba cap resposta, ho diu i proposa preguntar-ho a l'equip.
- **Accessibilitat per a l'ELA avançada** (pacient que no pot llegir, escriure ni tocar amb precisió):
  - **Lletra gran** (botó a dalt; es recorda al dispositiu).
  - **Llegeix-m'ho:** cada pregunta del check-in, les respostes dels dubtes i els propers passos tenen un altaveu. Fa servir la veu del navegador (cap servei extern); prefereix una veu catalana i, si no n'hi ha, la castellana.
  - **Respondre amb un polsador** (escombrat; botó dins de «Com estàs», només per al qüestionari; l'espai fa de polsador i canviar de pestanya l'atura): l'app ressalta i llegeix les opcions una a una, i el pacient prem qualsevol tecla, un polsador adaptat, la pantalla o un clic amb ratolí de cap o de mirada quan sent la seva. Esc l'atura. Sense veus instal·lades, avança cada 2 s.
  - **Nota de veu** en lloc d'escriure el missatge (`POST /api/checkin/voicenote`; es guarda a `data_proc/app_store/checkin/notes/`). No es transcriu: amb disàrtria el reconeixement de veu s'equivoca i podria canviar el que vol dir. El metge l'escolta.
  - **Qui respon:** el pacient o un familiar o cuidador; el metge ho veu a la safata, a la fitxa i a l'informe.
- **Guia de benvinguda:** el primer cop que s'entra a cada rol, s'enfosqueix la pantalla i s'il·lumina cada botó amb una explicació (Següent, Enrere, Saltar; fletxes i Esc). Al pacient, també la llegeix en veu alta. Es torna a veure amb «Guia ràpida» (metge) o l'interrogant (pacient).
- **Codi d'accés opcional:** amb la variable d'entorn `ALE_PIN`, totes les rutes `/api/` (menys `/api/health`) demanen el codi (capçalera `X-Ale-Pin`, o `?pin=` per als àudios). L'app el demana en entrar. Recomanat si obriu el túnel públic. En una versió real, cada pacient i cada professional tindria el seu usuari.
- **Reiniciar la demo** (menú del metge): el dispositiu torna als pacients sintètics i ignora el que hi havia guardat al servidor abans d'aquell moment. No s'esborra res; «Mostrar-ho tot» ho desfà. Guió de 3 minuts: `docs/guio_demo.md`.
- **Fita nova al check-in:** si el pacient diu des de casa que ja té la sonda (o la VNI), no es resten probabilitats de preguntes diferents («VNI primer» abans, «VNI quan ja hi ha sonda» després): surt «Fita nova» i el risc restant.
- **Ordre incert:** entre el 40% i el 60% surt «Ordre incert» amb els dos percentatges reals, mai un 50% fix.
- **Veu:** el servidor rebutja gravacions idèntiques (mateix fitxer en dues tasques).
- **Nota d’inici bulbar:** a la fitxa dels pacients bulbars, una línia diu on el model és més feble i per què (validació creuada; `exploracio_bulbar/resultats/`). No canvia cap predicció.
- **Pacients sintètics.** No hi poseu dades reals de pacients en una demostració. Els check-ins de la demo (Montse, Jordi i Núria) són sintètics i no es guarden al servidor; en Pere té el check-in pendent, per provar-lo en directe.
- **Objectiu per defecte de la fitxa: procediment.** Amb només FVC%, l'objectiu de necessitat infraestima el risc (bloc K).
