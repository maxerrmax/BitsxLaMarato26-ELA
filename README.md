<p align="center">
  <img src="docs/img/logo.svg" width="88" alt="Logotip d’Alè">
</p>

<h1 align="center">Alè</h1>

<p align="center">
  <b>Anticipar, a cada visita, si a una persona amb ELA li fallarà abans menjar o respirar.</b><br>
  bitsxLaMarató 2026 · Repte 1 · Gastrostomia en l’ELA
</p>

<p align="center">
  <img src="docs/img/portada.jpg" width="760" alt="Pantalla d’inici de l’app Alè: accés per al professional i per al pacient">
</p>

<p align="center">
  <b>0,917</b> AUC al test reservat · <b>7,5% predit, 7,9% observat</b> · explicació exacta de cada risc · seguiment de la veu des de casa
</p>

> **Prototip de recerca.** Les dades de la demostració són sintètiques. No és un producte sanitari ni s’ha validat per a decisions clíniques.

---

## El problema

Amb l’ELA, empassar i respirar s’afebleixen, però no en el mateix ordre per a tothom. **L’ordre ho canvia tot.** Si la respiració falla abans, posar la gastrostomia té més risc, i la guia europea (EAN 2024) recomana posar primer la ventilació no invasiva (VNI). Si falla abans la nutrició, cal parlar de la gastrostomia aviat, abans que caigui el pes: a ProGas (2015), perdre més d’un 10% multiplicava per 10,7 les *odds* de morir després.

A la consulta, el metge necessita respondre quatre preguntes a cada visita:

| | |
|---|---|
| **Què arribarà abans?** | Menjar (gastrostomia) o respirar (VNI) |
| **Quan?** | El risc a 3, 6 i 12 mesos |
| **Totes dues?** | La probabilitat de necessitar-les totes dues el proper any |
| **I si ja en té una?** | El risc de la segona quan la primera ja ha arribat |

Alè les respon totes amb **un sol model**, de manera que les xifres no es contradiuen mai entre elles.

## Què fa

### Per al metge

<table>
<tr>
<td width="50%"><img src="docs/img/entre_visites.jpg" alt="Safata Entre visites amb els pacients ordenats per prioritat"></td>
<td width="50%"><img src="docs/img/fitxa_resum.jpg" alt="Resum de la fitxa del pacient amb el risc de nutrició i de respiració"></td>
</tr>
<tr>
<td><b>Entre visites.</b> El que els pacients envien des de casa, ordenat per prioritat i amb el motiu. El risc es recalcula sense esperar la visita.</td>
<td><b>Fitxa en una pantalla.</b> Què arribarà abans, les quatre xifres clau i la corba de risc, amb els avisos de casa en una línia.</td>
</tr>
</table>

- **Per què aquest risc**, en paraules i en barres, i **què ha canviat** des de l’última visita.
- **Informe de visita en un clic**, fet amb plantilles (cap frase generada automàticament): evolució, risc, per què i punts per tractar segons la guia EAN, cadascun amb el seu motiu.
- **Conversa amb la família**: el mateix risc en llenguatge planer, amb una matriu de 100 persones.
- **Alerta de veu** amb els àudios per escoltar-los abans de decidir.
- **Com es llegeix**: un botó que explica cada gràfic i cada xifra de la pantalla.

### Per al pacient

<table>
<tr>
<td width="34%"><img src="docs/img/pacient_com_estas.jpg" alt="Qüestionari Com estàs, una pregunta per pantalla"></td>
<td>

- **Com estàs:** les preguntes de la consulta (ALSFRS-R), una per pantalla, amb la resposta de l’última vegada ja marcada. Dos minuts.
- **Veu:** 8 sons curts cada setmana, comparats amb la mateixa persona.
- **La meva veu:** frases gravades amb la pròpia veu per a un comunicador futur.
- **El meu espai:** què vol parlar a la visita i els propers passos que li deixa el metge, sense xifres de risc.
- **Dubtes:** respostes escrites a partir de guies i estudis, amb la font.
- **Per a l’ELA avançada:** lletra gran, lectura en veu alta, **mode polsador** (respondre amb una sola tecla), nota de veu en lloc d’escriure i opció que respongui un familiar.

</td>
</tr>
</table>

## Resultats

Avaluació **única i declarada** sobre **1.951 pacients que el model no havia vist mai** (test reservat, [partició per pacient](docs/particio_dades.md)). AUC dependent del temps.

| Objectiu | Nutrició primer, 6 m | Respiració primer, 6 m | Ordre, 12 m | Predit / observat a 6 m |
|---|---|---|---|---|
| **Procediment** (gastrostomia · VNI) | **0,917** [0,899–0,933] | **0,858** [0,833–0,882] | 0,862 | 7,5% / 7,9% · 10,1% / 9,5% |
| **Necessitat** (deglució ≤2 · CV <50%) | **0,863** [0,835–0,889] | **0,911** [0,890–0,931] | 0,865 | 12,3% / 12,6% · 15,7% / 14,9% |

- **Calibratge en validació interna:** de mitjana, quan diu un 8%, en passa un 8% (ECE 0,010–0,018). Caldrà comprovar-ho en una cohort externa. Coincideix amb la validació creuada (diferències ≤0,015).
- **Contra el mètode clàssic** (Cox per causa amb riscos competitius; validació creuada): millor en les 12 comparacions, amb IC que exclouen el zero; a la VNI, 0,853 contra 0,798.
- **Contra el model publicat** (Lizio 2026), sobre les mateixes visites (validació creuada): ordena igual (0,887 contra 0,879), però la fórmula publicada duplica el risc (ECE 0,093 contra 0,010).
- **Altres algorismes:** 10 famílies de models (xarxes neuronals incloses) i 36 configuracions no milloren més de ±0,005.
- **En una població clínica europea** (repesant com PRECISION-ALS; validació creuada): 0,901 i 0,858, i continua calibrat (9,7% predit contra 9,9% observat).
- **Serveix a la consulta** ([corbes de decisió](validació/corbes_decisio/README.md), validació creuada): a 6 mesos, el benefici net estimat de prioritzar les valoracions amb el model supera valorar tothom o ningú en tots els llindars del 5 al 50% (anàlisi exploratòria). Al 15%: +3,5 encerts nets per 100 visites a la gastrostomia, contra −8,6 si es valora tothom.
- **Depèn poc de l’ítem que defineix la fita** ([ablació](validació/ablacions/README.md), validació creuada): sense l’ítem de deglució que defineix la fita, la gastrostomia passa de 0,906 a 0,897; sense tot el bloc bulbar, a 0,836.

![Corbes de decisió a 6 mesos](validació/corbes_decisio/figures/api_6m.png)

Totes les xifres, amb el fitxer que les genera: [`results/xifres_presentacio.md`](results/xifres_presentacio.md).

## Explicabilitat

<p align="center">
  <img src="docs/img/fitxa_per_que.jpg" width="760" alt="Pestanya Per què: explicació en paraules i contribucions de cada grup de dades">
</p>

Cada risc s’explica amb **valors d’Owen exactes** sobre el mateix model que fa la predicció: les contribucions dels grups de dades (deglució, parla, funció motora, capacitat vital, pes…) **sumen exactament** el risc, amb error zero.

| Mètode | Error d’additivitat màxim | Coincideix en el factor principal |
|---|---|---|
| **Owen exacte (Alè)** | **0 punts** | **100%** |
| TreeSHAP + regla de la cadena | 16,2 punts | 60–62% |
| Shapley per variables | 0 punts, però un 37–39% de combinacions impossibles | 64% |

**Què mira el model**, de mitjana: per a la gastrostomia, la zona bulbar (11,3 punts, molt per sobre de la resta); per a la VNI, la capacitat vital (9,2) i els símptomes respiratoris (5,9). Coincideix amb el criteri clínic i ho ha après de les dades (associacions, no causes). Detalls a [`docs/interpretabilitat.md`](docs/interpretabilitat.md).

## La veu

102 persones amb ELA (cohort VOC-ALS), 18 amb disfàgia, 816 gravacions. Un pipeline propi treu **59 biomarcadors acústics** de 5 vocals i del pa-ta-ka.

| | AUC (deglució ≤2) |
|---|---|
| Mesures Praat bàsiques de l’Excel | 0,670 |
| Pipeline propi (V0) | 0,808 (p = 0,0099, 100 permutacions) |
| **Pipeline robust, entrenat amb soroll (V5, a l’app)** | **0,815** [0,68–0,92] |
| V5 amb so de telèfon simulat | 0,814 (el V0 cau a 0,581) |

A casa, cada persona **es compara amb ella mateixa**: 2 gravacions de pràctica, 3 de referència, i un límit igual a la referència més el canvi mínim detectable (0,32, mètode de Stipancic 2018). Una gravació per sobre és un canvi; dues seguides, una alerta. És un cribratge, no un diagnòstic, i no s’ha validat al llarg del temps.

## Com funciona per dins

```mermaid
flowchart LR
  A[PRO-ACT<br>9.751 pacients] --> B[Una predicció<br>a cada visita]
  B --> C[Model de cinc estats<br>XGBoost, mes a mes]
  C --> D[Què abans · quan<br>totes dues · en qualsevol ordre]
  C --> E[Valors d’Owen<br>per què aquest risc]
  F[Check-in de casa<br>ALSFRS-R i pes] --> C
  G[VOC-ALS<br>102 veus] --> H[59 biomarcadors<br>model V5]
  H --> I[Alerta personal<br>de la veu]
  D --> J[App<br>metge i pacient]
  E --> J
  I --> J
```

- **Model de cinc estats:** cap fita, nutrició primer, respiració primer, totes dues i mort, amb riscos competitius. 45 variables de consulta, sense analítiques.
- **Validació:** [partició per pacient](docs/particio_dades.md) (7.800 per entrenar en 5 folds, 1.951 de test), sense fuites de dades del futur.
- **Quan ja consta una fita**, el risc de la segona surt d’un model específic (gastrostomia amb la VNI ja posada: AUC 0,83).

## Posar-la en marxa

```powershell
pip install -r requirements.txt fastapi uvicorn python-multipart
python -m experiments.export_app --sense-analitiques   # paquet clínic de l’app (45 variables)
python -m experiments.export_app --separats            # risc de la segona fita
python -m experiments.voice_local                      # model de veu
uvicorn webapp.server:app                              # http://127.0.0.1:8000
```

Sense els models entrenats, l’app funciona en **mode demostració** amb xifres il·lustratives. Opcionalment, `ALE_PIN` activa un codi d’accés. Guió de la demo: [`docs/guio_demo.md`](docs/guio_demo.md).

Tests: `python -m unittest discover -s tests` (46) i `python -m experiments.check_app`.

## Estructura

```text
webapp/             App web: servidor FastAPI, interfície i funcions de seguiment
src/                Pipeline de dades, models, inferència i interpretabilitat
experiments/        Un script per experiment (validació, robustesa, test, veu…); índex a experiments/README.md
exploracio_bulbar/  Inici bulbar: vuit estratègies de mitigació
validació/          Ablacions i corbes de decisió del model final
results/            Resultats agregats i figures; xifres_presentacio.md és la font oficial
tests/              Tests automàtics del model, l’app i l’explicabilitat
docs/               Metodologia, auditories, guies, el guió de la demo i les imatges
examples/           Casos d’exemple de la interfície d’inferència
```

## Limitacions

- **Inici bulbar:** per a la deglució, 0,667 al test (60 casos), contra 0,863 en general. Sembla sobretot un efecte de composició: el 71% de les seves visites ja són a deglució 3, el pas més difícil de predir, i amb la mateixa deglució de partida el model funciona de manera semblant (0,72 contra 0,69, validació creuada; IC ample, no es pot descartar del tot un biaix). S’han provat 9 estratègies de correcció (les 8 d’[`exploracio_bulbar/`](exploracio_bulbar/resultats/experts_bulbars/README.md) i afegir l’historial de la deglució, [`results/exp13_bulbar_q3/`](results/exp13_bulbar_q3/README.md)) i 5 famílies de models més ([`results/exp14_bulbar_families/`](results/exp14_bulbar_families/README.md)), i cap no millora de manera clara. La fitxa ho avisa en els pacients bulbars.
- **Pacients d’assaig:** més joves i menys bulbars que a la consulta; cal recalibrar el model a cada hospital.
- **Dates deduïdes:** la gastrostomia i la VNI surten del qüestionari, i reflecteixen també decisions. Per això es prediu també la necessitat.
- **Sense estudi prospectiu:** no s’ha demostrat que millori la salut dels pacients. És el pas següent, juntament amb la validació externa i un test-retest real de la veu.

## Dades i privacitat

Les dades de PRO-ACT i VOC-ALS **no són al repositori** i no s’hi poden pujar: el `.gitignore` en bloqueja les carpetes i formats. Aquí només hi ha resultats agregats. L’estructura de les dades és a [`docs/DADES.md`](docs/DADES.md), i les notes de treball de l’equip, a [`docs/notes_de_treball.md`](docs/notes_de_treball.md).
