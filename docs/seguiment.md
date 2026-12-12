# Seguiment experimental entre visites

La funció de recerca `src.seguiment.seguiment` manté separades la puntuació acústica V5 i la predicció clínica. No s’ha validat amb àudios longitudinals vinculats a PRO-ACT.

```python
from src.seguiment import seguiment

resultat = seguiment(cas, dia, rutes, visita=observacions)
```

- `cas` conté únicament les visites anteriors. `dia` compta des de la primera visita. Les vuit gravacions i les observacions han de correspondre a la mateixa persona i al mateix dia. El sistema que fa la crida ha de garantir aquesta correspondència.
- Sense `visita`, es mostren la predicció anterior amb la seva data i la puntuació de veu amb els avisos de qualitat. No es genera cap risc nou.
- Amb `visita`, calen els camps obligatoris de la [interfície clínica](inferencia.md) excepte `day`, que s’indica a part, i `q3`, que pot faltar. No copieu mesures antigues com si fossin actuals.
- Si falta Q3, `scenarios` retorna cinc càlculs hipotètics. La veu no permet triar-ne un ni ponderar-los. Amb Q3 observat, `confirmed` retorna la predicció clínica de la nova visita. La confirmació correspon a la dada aportada, no a la predicció.
- Compareu els escenaris entre si al mateix horitzó. Respecte de la visita anterior també canvia la finestra temporal. No interpreteu `already_observed` ni `missing_vc_pct` com a risc zero.

En el cas fictici d’`examples/visit.json`, si amaguem Q3 a la visita del dia 75, la probabilitat de sonda inferida com a primer esdeveniment a sis mesos és del 9,4 % amb Q3=4, del 15,3 % amb Q3=3 i del 27,0 % amb Q3=2 (paquet de l’app, `clinical_form.joblib`: cinc estats, 45 variables; amb l’antic `clinical.joblib` de 53 variables eren 11,9 %, 18,8 % i 34,0 %). Amb Q3=0 o 1 ja s’ha assolit el criteri. L’exemple mesura la sensibilitat del model a Q3. Per quantificar el valor afegit de la veu caldrien gravacions vinculades al seguiment i als desenllaços.
