# Guió de la demo de l'app (3 minuts)

## Abans de començar (5 minuts abans)
1. `git pull` i engegar el servidor des de l'arrel:
   ```powershell
   $env:ALE_PIN = "1234"      # opcional: codi d'accés (trieu-ne un altre)
   uvicorn webapp.server:app
   ```
   Sense `ALE_PIN`, l'app no demana codi.
2. Obrir `http://127.0.0.1:8000` i entrar com a professional. El primer cop surt la **guia de benvinguda**: o la feu servir per començar la demo, o premeu **Saltar** abans. Després, **Reiniciar la demo** (menú de l'esquerra, a baix). L'app torna als 4 pacients sintètics i ignora el que s'hagi guardat abans al servidor. No s'esborra res; **Mostrar-ho tot** ho desfà.
3. Al mòbil (opcional, cal el túnel HTTPS: `cloudflared tunnel --url http://localhost:8000`): entrar com a pacient i triar **Pere V.**, que té el check-in pendent.
4. Comprovar que el menú diu **Models reals connectats**.

## Recorregut

| Temps | Pantalla | Què es fa | Què es diu |
|---|---|---|---|
| 0:00 | **Entre visites** (metge) | Res: és la primera pantalla. | «El metge no ha d'anar a buscar res: el que han enviat els pacients des de casa arriba ordenat. La Montse s'ennuega més i la seva veu ha canviat; en Jordi s'ofega en vestir-se.» |
| 0:20 | Targeta d'en Jordi | Assenyalar «VNI 65% → 75%». | «El model recalcula el risc amb les respostes de casa, sense esperar la visita ni fer espirometria. Ho comparem amb el mateix dia si no hagués canviat res, perquè la diferència sigui només el que ha dit el pacient.» |
| 0:40 | Fitxa de la Montse | **Obrir fitxa**: el **Resum** cap en una pantalla (titular, xifres, corba). Després la pestanya **Per què**. | «Quina arriba abans, quan, totes dues, i per què. Associacions del model, no causes.» |
| 1:10 | Fitxa → pestanya **Entre visites** | El check-in de casa i el **seguiment de la veu**, amb els àudios. | «Compara la persona amb ella mateixa. El límit és el canvi mínim detectable: més petit seria soroll. El metge escolta els àudios abans de decidir.» |
| 1:30 | **Informe de visita** | Clicar-lo. Ensenyar els punts per tractar amb el motiu. **Compartir els propers passos amb el pacient**. | «L'informe surt en un clic, fet amb plantilles: cap frase inventada. I el pacient rep només el que s'ha parlat, en llenguatge planer i sense xifres de risc.» |
| 2:00 | **Pacient** (mòbil o canviar de rol) → Pere | **Com estàs**: una pregunta per pantalla; canviar-ne una i arribar al resum i «Enviar». | «Les mateixes preguntes de la consulta, una a una. Ja surt marcada la de l'última vegada: si no ha canviat, «Igual, continuar».» |
| 2:20 | Pacient → **Com estàs** → **No puc tocar la pantalla: respondre amb un polsador** | Activar-lo, deixar que llegeixi dues opcions i prémer l'**espai**. Esc per sortir. | «Quan l'ELA avança, moltes persones ja no poden escriure ni tocar la pantalla. L'app llegeix les opcions i n'hi ha prou amb un polsador o un ratolí de mirada. També poden deixar una nota de veu, o respondre-ho un familiar.» |
| 2:40 | Pacient → **La meva veu** i **El meu espai** | Ensenyar el banc de veu i els propers passos que ha enviat el metge. | «I coses per a ell: guardar la seva veu per al futur i tornar a llegir amb calma què es va acordar.» |
| 2:55 | Metge → **Entre visites** | Ensenyar que el check-in d'en Pere ja hi és. | «I el cercle es tanca: ja és a la llista del metge.» |

## Per explicar el model (sense diapositives)
Menú del metge → **El nostre model**. La barra de dalt porta a cada secció. Tres preguntes probables del jurat:
- **«I els pacients bulbars?»** → secció **On falla**: al test, 0,667 a la deglució (60 casos). Sembla sobretot composició, però no es pot descartar del tot un biaix; hem provat 9 correccions i 5 famílies de models més, sense millora clara, i no n'hem posat cap que no puguem demostrar.
- **«No feu trampa amb l'ítem de la deglució?»** → **Comparació** → «Depèn de l'ítem que defineix la fita?»: sense Q3, la gastrostomia passa de 0,906 a 0,897.
- **«Serveix a la consulta?»** → **Comparació** → corbes de decisió: a 6 mesos, el benefici net estimat supera valorar tothom en tots els llindars del 5 al 50% (anàlisi exploratòria).

Les xifres de la cita de la Montse (53%) i d'en Jordi (VNI 65% → 75%) són les de la demo en net: premeu **Reiniciar la demo** abans de començar.

## Si alguna cosa falla
- **No surt «Models reals connectats»:** l'app funciona igual en mode demostració, amb xifres il·lustratives. Dir-ho i continuar.
- **El micròfon no funciona al mòbil:** cal HTTPS (el túnel). Fer la part del pacient al portàtil.
- **La veu en veu alta sona amb accent castellà:** el navegador no té veu catalana. Obriu l'app amb **Microsoft Edge** (amb internet porta les veus catalanes Joana i Enric, i l'app les tria soles). Si no hi ha internet, el funcionament és el mateix.
- **Hi ha dades estranyes d'altres proves:** **Reiniciar la demo**.
