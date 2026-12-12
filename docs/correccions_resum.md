# Correccions al "Resumen_proyecto_ELA.pdf" (12/12)

El resum és bo: és honest, està ben estructurat i la taula de què és sòlid i què no té el to que convé davant el jurat. Però es va escriure abans de la feina del 12/12 a la tarda. Les xifres de sota surten totes de `results/xifres_presentacio.md` (la font única per a les diapositives).

## 1. El model de l'app ja no és l'XGBoost de primer esdeveniment
- **On:** pàgines 1 i 3, i apartat 4.2.
- **Diu:** "XGBoost clínic amb 53 variables" i el multiestat com una peça complementària.
- **Ha de dir:** l'app fa servir el **model de cinc estats** (cap, nutrició primer, respiració primer, tots dos i mort) amb **45 variables**, sense les 8 analítiques. Totes les xifres de la fitxa surten d'aquest únic model. Per això P(tots dos) mai supera P(algun primer esdeveniment).

## 2. Ara hi ha avaluació al test (bloc K)
- **On:** apartats 5 i 10.1.
- **Diu:** "les xifres de l'app són de validació creuada; el test no és verge".
- **Ha de dir:** s'ha fet **una sola avaluació declarada** amb el paquet exacte de l'app (1.951 pacients que el model no ha vist mai):
  - Procediment: gastrostomia primer **0,917**, VNI primer **0,858**.
  - Necessitat: deglució ≤2 **0,863**, CV<50% **0,911**.
  - Calibratge: ECE 0,010–0,018. Procediment a 6 m: predit 7,5% contra observat 7,9%.
- Cal mantenir l'avís que el test ja s'havia fet servir abans amb els comparadors de 58 variables (bloc F).

## 3. AUC de l'ordre
- **On:** pàgina 1, la xifra destacada.
- **Diu:** 0,87–0,88.
- **Ha de dir:** **≈0,86**, la xifra conservadora amb el punt mig: test 0,862 (procediment) i 0,865 (necessitat), bloc K. La de 0,88 depèn de censurar els intervals que se solapen (bloc B).

## 4. Lizio 2026
- **On:** taula de què és sòlid.
- **Diu:** "millorem els models publicats", amb ECE 0,098 contra 0,022 (eren del test antic).
- **Ha de dir:** sobre les mateixes visites, **discriminació equivalent** (0,887 contra 0,879; reajustat, +0,003 [−0,005, +0,012]) i **calibratge molt millor** (ECE 0,010 contra 0,093). Bloc G.

## 5. Transport a una població clínica
- **On:** apartat 1.2 i taula de què és sòlid.
- **Diu:** "pendent" o "no provat".
- **Ha de dir:** continua sense validació externa, però ara hi ha una simulació. Repesat com PRECISION-ALS (27,8% bulbar, 63,9 anys), dona 0,901 i 0,858, i continua calibrat (predit 9,7% contra observat 9,9%). Bloc J.

## 6. Falta la comparació amb el Cox clàssic
El Cox per causa amb riscos competitius és el model que faria un bioestadístic. L'app el millora en les 12 mètriques, amb intervals que no inclouen el zero. El guany més gran és en la VNI: 0,853 contra 0,798. Bloc J.

## 7. Inici bulbar
- **On:** apartats 5.3 i 10.1.
- **Diu:** "≈0,82".
- **Ha de dir:** al test, **0,805** (gastrostomia) i **0,667 [0,541–0,779]** (deglució ≤2). Amb inici bulbar, el model ordena pitjor qui arribarà abans a deglució ≤2. Bloc K.

## 8. Vista de la demo amb només FVC%
Falta aquest punt. Quan només hi ha FVC%, el risc de necessitat queda infraestimat (8,9% predit contra 12,6% observat). Bloc K.

## 9. Exemple de la María
- **On:** apartat 3.3.
- **Diu:** 35,1% i 11,9 / 18,8 / 34,0%.
- **Ha de dir:** amb el model de l'app, **30,7%** i **9,4 / 15,3 / 27,0%** (`docs/seguiment.md`).

## 10. Explicabilitat
- **On:** apartats 8 i 9.
- **Ha de dir:**
  - Ja està integrada a l'app, a "Per què aquest risc" i "Què ha canviat des de la visita anterior", amb valors d'Owen exactes sobre el model de cinc estats.
  - Les figures s'han regenerat.
  - Una explicació completa triga **~7,5 s** (no 0,2–1,3 s).
  - Les xifres de l'exemple són les de `docs/interpretabilitat.md`.

## 11. App
- **On:** a tot el document.
- **Diu:** "Streamlit".
- **Ha de dir:** la demo és la **webapp FastAPI** (`webapp/`), amb aquestes funcions:
  - agenda;
  - fitxa;
  - conversa amb la família (matriu de 100 persones);
  - explicació;
  - gravació guiada de veu;
  - alerta revisable.

## 12. Gastrostomia o VNI "en qualsevol ordre" (nou)
La fitxa ara també mostra P(gastrostomia en 12 m, sigui la primera o la segona fita) i el mateix per a la VNI. Surt del mateix model de cinc estats i està ben calibrada:
- gastrostomia: AUC 0,861, predit 16,9% contra observat 17,3%;
- VNI: AUC 0,803, predit 20,4% contra observat 19,7%.

Si només mirem "primer", s'infraestima: 13,4% en lloc de 17,3%. Bloc L.

## 13. Possible fuga per R1/R2
Era un bon apunt del resum, i ja s'ha provat. Sense dispnea ni ortopnea, la VNI passa de 0,853 a 0,838 (−0,015) i la resta no canvia. El model no en depèn, i continua per sobre del Cox (0,798). Bloc L.

## 13b. Models separats o model únic
- **Diu:** el resum diu que els models separats antics (gastrostomia 0,892, VNI 0,850) eren millors.
- **Ha de dir:** comparats de manera justa (mateixes visites, mateix resultat), **empaten** amb el model de cinc estats (Δ ≤ 0,007). La diferència antiga venia de comparar visites diferents.
- **Què fa ara l'app:**
  - Abans de la primera fita, fa servir només el model de cinc estats, perquè és coherent.
  - Quan ja consta una fita, fa servir el model separat de l'altra. Gastrostomia amb la VNI ja posada: AUC 0,83. Bloc M.

## 14. Llindars de veu
Ara surten de dades, i ja estan aplicats a l'app (bloc H):
- **Límit personal:** referència + canvi mínim detectable (MDC95 = 0,32, mètode de Stipancic 2018). Abans era referència + 2 DE.
- **Canvi i alerta:** una gravació per sobre del límit és un **canvi**; dues de seguides, una **alerta**.
- **Gravació no comparable:** baixada de més de 0,32 (abans, 0,12).
- **Zona de risc:** puntuació ≥0,14, el punt amb sensibilitat del 80% per a deglució ≤2. És informativa: no dispara l'alerta.

## Què es manté tal com està
- La distinció entre necessitat i procediment.
- Els sis biaixos.
- Les reserves sobre la veu.
- La frase per al jurat.
