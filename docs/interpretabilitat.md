# R1 · Interpretabilitat individual i longitudinal

Prototip de recerca. Explica les prediccions dels models clínics conjunts congelats (`joint_nec`, `joint_proc`) sense modificar-los ni canviar el contracte de `src.inference`.

> **Integració amb l'app (12/12).** `src.inference.predict` dona totes les xifres amb el model de **cinc estats** del paquet actiu (`clinical_form.joblib`, 45 variables sense analítiques). `_cif` detecta aquest model (variable `state`) i l'explica a ell, de manera que la paritat amb la predicció oficial continua sent exacta. El joc i els valors d'Owen no canvien: la descripció matemàtica de sota s'aplica igual, amb $F$ calculada per `src.state_inference.predict_states`. L'app web ho mostra a la fitxa (`POST /api/explain`). Els exemples (`examples/interpretabilitat/*.json`, figures de cascada i PDF) s'han regenerat amb aquest model. La comparació de mètodes i la importància global (`results/interpretabilitat/*.csv`, secció 6) es mantenen tal com es van calcular, amb el model de primer esdeveniment de 53 variables: comparen mètodes d'explicació (TreeSHAP només està definit sobre els logits d'aquell model), no models. Fitxers:

| Fitxer | Contingut |
|---|---|
| `src/interpretabilitat.py` | Motor (valors d'Owen exactes sobre la CIF), API `explicar(cas)`, textos en català, CLI |
| `src/interpretabilitat_referencia.json` | Perfil de referència: medianes agregades de la cohort d'entrenament, sense files individuals |
| `tests/test_interpretabilitat.py` | 15 proves: definició d'Owen, paritat amb el pipeline, fidelitat, absents, estabilitat, futur, temps |
| `experiments/exp7_referencia.py` | Recalcula el perfil de referència (entrenament, només agregats) |
| `experiments/exp7_interpretabilitat.py` | Comparació de metodologies i importància global en parells de visites d'entrenament |
| `experiments/exp7_exemples.py`, `experiments/exp7_pdf.py` | Pacients sintètics, JSON d'exemple, gràfics i PDF |
| `examples/interpretabilitat/*.json` | Entrada i sortida per a cinc pacients ficticis |
| `results/interpretabilitat/` | Gràfics i taules agregades |
| `docs/interpretabilitat.pdf` | Resum breu |

```bash
python -m src.interpretabilitat --case examples/visit.json
python -m unittest tests.test_interpretabilitat
python -m experiments.exp7_interpretabilitat cohort --pacients 300   # dades privades d'entrenament, ~15 min
python -m experiments.exp7_exemples exemples && python -m experiments.exp7_exemples cohort && python -m experiments.exp7_exemples pdf
```

## 1. Què cal explicar

El model és un XGBoost multiclasse en temps discret. Per a la visita amb vector de característiques $x$ i cada mes $j = 1..12$, dona $h_{j,c}(x) = \mathrm{softmax}_c(m_{j,0..3}(x))$, amb $c = 0$ (cap esdeveniment), 1 (nutrició), 2 (respiració) i 3 (mort). L'aplicació mostra la incidència acumulada del primer esdeveniment (`fp.cif`):

$$F_{k,H}(x) = \sum_{j \le H} S_{j-1}(x)\, h_{j,k}(x), \qquad S_j(x) = \prod_{i \le j} h_{i,0}(x), \qquad H \in \{3, 6, 12\}$$

i `event_free` $= 1 - \sum_k F_{k,H}$.

**Per què no TreeSHAP sobre els logits.** TreeSHAP reparteix exactament cada logit $m_{j,c}(x) = b + \sum_f \psi_{f,j,c}(x)$. Però $F$ és una composició no lineal de 48 logits (softmax mensual, producte de supervivències, suma), i els valors de Shapley no es conserven per transformacions no lineals: $\sum_f \phi_f \neq \Delta F$. A més, en riscos competitius el signe pot canviar. Una variable que puja el logit de la respiració també redueix $S_j$ i, per tant, pot *baixar* la CIF de nutrició. Sumar contribucions de logits per mesos no dona una explicació en l'escala de probabilitat que veu el clínic. Ho quantifiquem a la secció 6.

## 2. Alternatives considerades

| Alternativa | Escala | Additiva en la CIF | Problema principal |
|---|---|---|---|
| TreeSHAP als logits mensuals | logit | No | No explica la probabilitat. Signe enganyós en riscos competitius |
| TreeSHAP + regla de la cadena (linealitzar $F$ al punt mig) | CIF | Aproximada | Error de linealització, gran quan el canvi és gran |
| KernelSHAP / SurvSHAP(t) sobre la CIF amb les 53 característiques | CIF | Sí (esperança) | Mostreig. Vectors incoherents (bulbar3 ≠ Q1+Q2+Q3, pendents incompatibles). Doble comptatge del mateix ítem a través de nivell, pendent i suma |
| SHAP condicional / observacional | CIF | Sí | Requereix la distribució condicional (dades de pacients en temps d'execució) i barreja correlació amb atribució |
| Contrafactual d'una variable cada vegada | CIF | No | Ignora interaccions: la suma no és el canvi |
| **Owen exacte sobre les variables d'entrada (escollit)** | **CIF** | **Exacta** | Cost exponencial en el nombre de grups, acotat aquí (≤ 6.400 coalicions per objectiu) |

## 3. Metodologia escollida

**Jugadors.** Són les variables del contracte d'inferència, no les característiques del model: ítems ALSFRS-R (`q1`–`q9`, `r1`, `r2`), capacitat vital (`fvc_*`/`svc_*` com un sol jugador), pes, pols, freqüència respiratòria, i el perfil (edat, sexe, inici bulbar, data d'inici). El jugador `temps` només existeix en l'explicació longitudinal. Les 53 característiques (sumes, pendents globals i a 120 dies, acceleracions, ràtios, canvis de pes, dies des de la mesura) **es recalculen** per a cada coalició amb el mateix codi del pipeline. Una mateixa informació (p. ex. Q3 dins de `Q3_Swallowing`, `bulbar3`, `pend_Q3`, `pend_bulbar`, `bulbar_ratio`, `dfs_inici`) té un sol propietari i no es compta dues vegades.

**Joc.** Per a una causa $k$ i un horitzó $H$:

$$v(S) = F_{k,H}\big(\mathrm{pipeline}(\text{historial híbrid}_S)\big)$$

Es calcula vectorialment per a les 3 causes, `event_free` i els 12 mesos en una sola crida al model.

- **Transversal** (per què aquest risc). La línia de base és un *perfil de referència*: nivell i pendent mensual medians de cada variable entre els landmarks d'entrenament de l'objectiu (`exp7_referencia.py`, 24.856 landmarks a `joint_proc` i 11.355 a `joint_nec`), avaluats als mateixos dies de visita del pacient i ancorats a la visita actual. Sexe i inici bulbar prenen la categoria majoritària. A l'híbrid $S$, les variables de $S$ tenen tota la trajectòria del pacient i la resta, la de referència.
- **Longitudinal** (per què ha canviat). La línia de base és la visita anterior: l'historial `visits[:-1]`. A l'híbrid $S$, la visita nova conté els valors actuals de les variables de $S$ i repeteix els de la visita anterior per a la resta («si no hagués canviat»), inclosa l'absència de mesura. Si `temps` ∈ $S$, la visita nova va al seu dia. Si no, substitueix l'anterior al dia de l'anterior (mateix canvi, sense temps transcorregut). Per construcció, $v(\varnothing)$ és exactament la predicció anterior de l'aplicació i $v(N)$, l'actual.

Cada híbrid longitudinal és un historial vàlid del contracte d'entrada. Els tests ho comproven passant-lo per `src.inference.visit_features`.

**Agrupació clínica** (fixada a priori): deglució {q3}; parla i salivació {q1, q2}; funció motora {q4, q6–q9}; símptomes respiratoris {r1, r2}; capacitat vital; pes; constants {pols, freqüència respiratòria}; perfil i durada {edat, sexe, inici bulbar, inici dels símptomes}; temps.

**Valor d'Owen** (Shapley jeràrquic). Per al jugador $i$ del grup $g$, amb $G$ grups, $Q_R$ la unió dels grups de $R$ i $m = |g|$:

$$\phi_i = \sum_{R \subseteq \mathcal{G}\setminus\{g\}} \frac{|R|!\,(G-|R|-1)!}{G!} \sum_{T \subseteq g\setminus\{i\}} \frac{|T|!\,(m-|T|-1)!}{m!}\,\big[v(Q_R \cup T \cup \{i\}) - v(Q_R \cup T)\big]$$

Es calcula de manera exacta: s'enumeren les coalicions necessàries, s'avaluen en lot i es combinen amb `np.add.at`. Les variables idèntiques a la línia de base són jugadors nuls. S'eliminen abans, cosa que no altera els valors de la resta (provat a `test_jugador_nul_es_pot_eliminar`). Al pitjor cas, amb tots els jugadors transversals actius, calen 6.400 coalicions × 12 mesos.

**Rendiment.** El pipeline amb pandas costa ~10 ms per historial. Per això `_caracteristiques` el replica amb NumPy (~65 µs), reutilitzant `fp._pendent` i `fp._pendent_win` amb memòria cau. La paritat és **exacta** (igualtat bit a bit) amb `visit_features` en 300 casos aleatoris amb patrons d'absència diversos i en tots els híbrids provats.

## 4. Garanties matemàtiques

1. **Eficiència exacta.** $\sum_i \phi_i = F(x) - F(\text{base})$ per a cada causa i horitzó. Longitudinal: és exactament la variació que veu l'usuari (a `examples/visit.json`, gastrostomia primer a 12 mesos: 6,7% → 29%, i les contribucions sumen +22,5 pp). Error observat ≤ 3·10⁻¹⁶. `fidelitat` el retorna i `explicar` llança un error si supera 10⁻⁹.
2. **Fidelitat al model final.** S'expliquen les CIF que retorna `predict`, no un substitut. `fidelitat.*_paritat` compara $v(N)$ (i $v(\varnothing)$ en longitudinal) amb `predict` a cada crida.
3. **Coherència entre causes.** Les quatre categories sumen 1. Per linealitat, les contribucions de cada factor a nutrició, respiració, mort i `event_free` sumen 0.
4. **Jugador nul, simetria, linealitat i propietat del quocient.** El total d'un grup és el valor de Shapley del joc entre grups, i dins del grup es reparteix amb Shapley (Owen, 1977). Les variables sense canvi reben exactament 0.
5. **Estabilitat (Lipschitz en el joc).** Si dos jocs difereixen com a molt en $\varepsilon$ a cada coalició, $|\phi'_i - \phi_i| \le 2\varepsilon$, perquè els pesos sumen 1 i cada terme és una diferència. Una perturbació petita de les dades no mou les explicacions més del que mou el model en algun historial híbrid. Provat a `test_estabilitat_davant_perturbacions`. Els arbres són constants a trossos: quan una perturbació creua un llindar, el salt és real del model.
6. **Coherència entre visites.** La suma de contribucions de les variacions consecutives és el canvi total entre la primera i l'última visita (telescòpica, `test_coherencia_entre_visites`).
7. **Sense informació futura.** L'explicació només rep l'historial fins a la consulta. La predicció anterior es calcula amb `visits[:-1]` i no depèn de la visita actual (provat). Cap híbrid té dies posteriors a la visita actual. La referència només usa la partició d'entrenament.
8. **Determinisme.** No hi ha mostreig. Dues crides donen el mateix JSON (excepte `temps_ms`).

## 5. Interpretació longitudinal

- **Desplaçament de l'horitzó.** La predicció anterior a $H$ mesos cobreix $(d_{t-1}, d_{t-1}+H]$ i l'actual, $(d_t, d_t+H]$. A més, l'actual està condicionada a no haver tingut cap esdeveniment fins a $d_t$. La variació no és una actualització d'una mateixa probabilitat. Comparem el que veu el clínic a cada visita. El jugador `temps` recull el que canvia només pel temps transcorregut: edat, durada de la malaltia, dies des de l'última capacitat vital i, sobretot, pendents. Amb els mateixos valors, més temps implica una progressió més lenta. Per això sovint redueix el risc. Els textos ho indiquen explícitament.
- **Dades absents.** «Sense canvi» vol dir que la visita nova registra el mateix que l'anterior, també l'absència. Si la capacitat vital no es mesura a la visita nova, el pipeline arrossega l'última mesura (`dies_vc` augmenta). La contribució de la capacitat vital reflecteix aleshores el temps sense mesura, no un canvi fisiològic. En l'explicació transversal, una variable absent té contribució pròpia (absència contra valor de referència) i surt marcada `absent: true`.
- **Contribució predictiva no és causalitat.** «Deglució +6 pp» vol dir que, segons el model i amb la resta de variables com estan, observar el canvi de l'ítem 3 mou l'estimació 6 punts. No vol dir que millorar la deglució baixaria el risc 6 punts, ni que la deglució causi l'esdeveniment. Les etiquetes són intervencions inferides (decisions, no només necessitat) i les variables estan correlacionades (pes amb disfàgia, capacitat vital amb dispnea). Els textos usen plantilles amb «segons el model», sense verbs causals ni recomanacions (`test_determinisme_json_i_textos`).

## 6. Validació i resultats

**Tests** (`python -m unittest tests.test_interpretabilitat`, 15 proves, ~20 s). Owen coincideix amb la definició per permutacions i amb Shapley en grups unitaris. Eliminar jugadors nuls no altera la resta. Paritat exacta amb `visit_features` (300 casos aleatoris) i en els híbrids longitudinals, que són historials vàlids. Comprovem fidelitat i additivitat per grups i variables, la suma zero entre desenllaços, i que les variables sense canvi contribueixen 0. També cobrim l'absència d'informació futura, les dades absents i `missing_vc_pct`, `already_observed`, la cota d'estabilitat, la coherència telescòpica, el determinisme i l'absència de verbs causals o recomanacions. Una crida triga menys de 10 s. `predict` dona el mateix que `examples/prediction.json` després d'explicar.

**Comparació de metodologies** (`exp7_interpretabilitat.py`). Parells de visites ALSFRS consecutives d'entrenament, convertits al format de l'aplicació (mesures enganxades a la primera visita posterior, ≤ 30 dies, sense analítiques), un parell per pacient. Mètriques sobre les variacions de nutrició, respiració i mort a 3, 6 i 12 mesos. Per comparar amb mètodes que no comparteixen jugadors, s'ajunten deglució i parla/salivació en «bulbar» i les característiques mixtes (`bulbar_ratio`, `dfs_inici`, `mes`) en un grup propi. Taula completa: `results/interpretabilitat/comparacio_metodes.csv`.

| Mètode | Objectiu | Error additivitat mitjà / màx. (pp) | Diferència amb Owen (pp) | Mateix factor principal | Mateix signe (\|φ\| > 1 pp) | Variació per llavor (pp) | Vectors incoherents | ms (mediana) |
|---|---|---|---|---|---|---|---|---|
| Owen exacte (proposat) | joint_nec | 0,000 / 0,0 | 0,000 | 100% | 100% | 0,000 | — | 8 |
| Owen exacte (proposat) | joint_proc | 0,000 / 0,0 | 0,000 | 100% | 100% | 0,000 | — | 11 |
| TreeSHAP logits + regla de la cadena | joint_nec | 0,173 / 16,2 | 0,396 | 62% | 87% | — | — | 7 |
| TreeSHAP logits + regla de la cadena | joint_proc | 0,076 / 5,8 | 0,479 | 60% | 84% | — | — | 8 |
| Shapley per característiques (32 permutacions) | joint_nec | 0,000 / 0,0 | 0,323 | 64% | 86% | 0,020 | 37% | 23 |
| Shapley per característiques (32 permutacions) | joint_proc | 0,000 / 0,0 | 0,393 | 64% | 84% | 0,024 | 39% | 28 |
| Un grup cada vegada | joint_nec | 1,300 / 47,9 | 0,195 | 86% | 98% | — | — | 4 |
| Un grup cada vegada | joint_proc | 1,566 / 23,0 | 0,245 | 81% | 97% | — | — | 4 |

La variació mitjana entre visites consecutives és petita (|Δ| mitjà de 3,9 pp a joint_nec i 3,5 pp a joint_proc, amb visites gairebé mensuals). Per això les mitjanes de diferència són baixes. Les diferències importants apareixen als canvis grans:
- **TreeSHAP + cadena** no és additiu (fins a 16 pp d'error en un parell). Només coincideix amb el factor principal d'Owen en un ~61% dels casos i amb el signe en un ~85%. Sobre els logits sols, l'escala ni tan sols és una probabilitat.
- **Un grup cada vegada** és el més barat i, amb pocs canvis per visita, s'acosta a Owen de mitjana. Però la suma no és el canvi: fins a 48 pp d'error quan canvien diversos dominis alhora (interaccions de deglució amb pes o temps).
- **Shapley per característiques** és additiu per construcció, però el 37–39% dels vectors avaluats són impossibles (p. ex. `bulbar3` ≠ Q1+Q2+Q3). Reparteix el mateix ítem entre nivell, pendent i suma. Depèn de la llavor i és el més lent.
- **Owen exacte** és additiu fins a la precisió de la màquina, determinista i coherent, i el seu cost (8–11 ms per explicació longitudinal i objectiu, mediana) és similar al de TreeSHAP. Facilitat d'integració: un sol mòdul Python sense dependències noves (TreeSHAP requeriria lligar-se a XGBoost; KernelSHAP, a `shap` i a un fons de dades).

**Estabilitat i temps** (`estabilitat_i_temps.csv`). Amb una perturbació de pes +0,1 kg i capacitat vital +0,5 punts, el canvi màxim d'una contribució és del mateix ordre que el canvi de la predicció. Moltes vegades és 0 (no es creua cap llindar). En una CPU portàtil, una crida completa a `explicar` (2 objectius, transversal i longitudinal) triga 0,2–1,3 s amb el model de primer esdeveniment i ~7,5 s amb el de cinc estats de l'app (cada avaluació propaga tres estats); l'app la calcula una vegada per visita i la desa.

**Importància per horitzó** (`importancia_global.csv`, `fig_importancia_*.png`). Mitjana de |contribució| per grup, mes i desenllaç, derivada de les explicacions locals. Descriu el comportament del model en aquesta població, no la causalitat.

## 7. Integració amb l'aplicació

```python
from src.interpretabilitat import explicar
resultat = explicar(cas)  # mateix JSON que src.inference.predict; ValueError si no és vàlid
```

Estructura de la sortida (exemples complets a `examples/interpretabilitat/`):

```text
version, model_version, research_only, metode, day, previous_day, avis, limitacions[], temps_ms
dades_absents: {variables[], analitiques, nota}
joint_nec | joint_proc:
  status                         # igual que predict: ok | already_observed | missing_vc_pct
  motiu                          # només si status != ok (llavors no hi ha res més)
  actual  {"3"|"6"|"12": {nutrition_first, respiration_first, death_first, event_free}}
  anterior {status, day, clinical?} | null
  canvi   {"3"|"6"|"12": {...}} | null
  states_both_12m                # no s'explica
  transversal | longitudinal:
    linia_base  {"3": {...}}     # referència o visita anterior
    grups[]     {id, etiqueta, variables[], detall, contribucio{"3": {desenllaç: φ}}}
    variables[] {id, etiqueta, grup, valor, valor_text, absent, sense_canvi,
                 referencia/referencia_text | anterior/anterior_text, contribucio}
    principals  {"12": {nutrition_first: {augmenten[], redueixen[]}}}   # màx. 3, |φ| ≥ 0,5 pp
    text        {"12": {nutrition_first: "..."}}                         # plantilla en català
  longitudinal = {status: "no_disponible", motiu} si no hi ha visita anterior vàlida
  fidelitat {transversal_paritat, transversal_additivitat, longitudinal_paritat, longitudinal_additivitat}
```

Les contribucions són probabilitats (0,031 = +3,1 pp). Per a cada horitzó i desenllaç, `linia_base + Σ grups = actual`.

Recomanacions per al frontend:
- Mostra la cascada linia_base → grups → actual (`results/interpretabilitat/fig_cascada_*.png`) i el text del mateix horitzó i desenllaç que el gràfic principal.
- Mostra sempre `avis`. No presentis les contribucions com a efectes d'una intervenció.
- Si `status != ok`, mostra l'estat de `predict`, no una explicació. Si `longitudinal.status == no_disponible`, amaga la vista de canvi.
- Marca les variables `absent: true` com a «dada no disponible», no com a valor bo o dolent.
- `temps_ms` és informatiu. La crida no fa xarxa ni llegeix dades de pacients, només el model i el JSON de referència.

## 8. Limitacions

- La referència transversal és un perfil sintètic de medianes de PRO-ACT (pacients d'assaig, més joves i menys bulbars). Una altra referència canvia les contribucions, però no la predicció. Les medianes dels pendents dels ítems són 0, perquè la majoria de landmarks no canvien entre visites.
- Els híbrids transversals poden tenir ítems no enters (trajectòria de referència) i combinacions poc habituals (p. ex. deglució del pacient amb parla de referència). Sempre passen pel pipeline real.
- L'agrupació és fixa. Les variables molt correlacionades es reparteixen el crèdit segons Owen, i una agrupació diferent donaria un repartiment diferent dins del grup (no del total d'un grup unitari).
- No s'explica `states_both_12m` (model multiestat). Es podria fer amb el mateix motor.
- La cohort d'avaluació és d'entrenament i convertida al format de l'aplicació. No hi ha validació externa ni prospectiva, ni avaluació amb clínics de la comprensió dels textos.
- Les explicacions hereten els biaixos del model: etiquetes inferides, selecció d'assaig, censura informativa (vegeu `docs/auditoria_entrega.md`).

## Referències

- Owen G. Values of games with a priori unions (1977). Shapley L. A value for n-person games (1953).
- Sundararajan M, Najmi A. The many Shapley values for model explanation. ICML 2020 (baseline Shapley).
- Lundberg S et al. From local explanations to global understanding with explainable AI for trees. Nat Mach Intell 2020 (TreeSHAP).
- Krzyziński M et al. SurvSHAP(t): time-dependent explanations of machine learning survival models. Knowl-Based Syst 2023.
- Janzing D, Minorics L, Blöbaum P. Feature relevance quantification in explainable AI: a causal problem. AISTATS 2020.
