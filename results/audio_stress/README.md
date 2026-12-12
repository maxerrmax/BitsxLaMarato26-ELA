# Assaig acústic reproduïble

Hi participen 102 persones amb ELA, 18 de les quals tenen Q3 ≤ 2. Cada persona fa vuit tasques, amb un total de 816 WAV. El control tècnic inclou també 51 participants del grup de control, fins a 1.224 WAV. Els límits de qualitat són heurístics. S’ha detectat un avís de nivell baix i cap de saturació, durada curta o component continu. Els avisos no exclouen cap participant.

Des de l’arrel del projecte, executeu les ordres següents en l’entorn d’exp4 amb SciPy i sense librosa.

```bash
umask 077
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.audio_quality_audit
python -m experiments.audio_stress
python -m experiments.audio_phone
python -m experiments.audio_compare
python -m experiments.audio_export
python -m unittest discover -s tests
```

La memòria cau privada de `data_proc/pilot/audio_stress` es reutilitza per condició. Si canvieu un filtre o la cohort, feu servir una carpeta de memòria cau buida. Per regenerar la guia a partir dels resultats agregats, instal·leu ReportLab i les fonts Noto Sans i executeu `python experiments/team_pdf.py`.

## Disseny

V0 és la referència de 59 variables. V1 centra el senyal i aplica un filtre de pas alt de 60 Hz. V2 aplica atenuació espectral per banda. V3 adapta el llindar de detecció d’activitat al nivell de fons. V4 torna a mostrejar a 8 kHz i després a 16 kHz. V5 s’entrena amb les dades originals i una còpia amb soroll de color a 12–24 dB. V6 combina V1, V4 i augment de dades. V0_bandmatch filtra només la prova `band`. Es comparen variants completes sense explorar exhaustivament els paràmetres.

S’agrupen les vuit tasques abans de dividir les dades per persona. Es fan cinc particions externes estratificades i tres d’internes per triar la regularització que minimitza la puntuació de Brier als originals. Les còpies només entren en l’ajust si el participant forma part de l’entrenament. Interessa maximitzar l’AUC i la precisió mitjana (AP) i minimitzar la puntuació de Brier.

`lo_delta` i `hi_delta` delimiten l’interval percentil del 95 % de la diferència d’AUC respecte de V0 en la mateixa condició. Es calculen amb 2.000 remostreigs aparellats per participant de les prediccions fora de mostra. No incorporen la incertesa del reentrenament ni corregeixen la selecció múltiple.

## Condicions

- `clean` correspon als WAV originals. `room` afegeix una reflexió de 60 ms i soroll de baixa freqüència a 10 dB. `band` afegeix soroll per sobre de 4,2 kHz a 20 dB.
- `phone` simula un canal de 48 kHz amb un filtre de 120 Hz, dues reflexions, brunzit i soroll blanc a 8–18 dB. `phone_matched` també ajusta la banda abans d’extreure les variables. No es reconstrueix el contingut vocal d’alta freqüència absent de la font de 8 kHz.
- Només V0 i V5 passen la prova addicional `phone`. V5 obté la millor AUC en les tres condicions comunes. L’opció `--robust` utilitza V5 per als originals i V5 amb ajust de banda per a entrades de més de 8 kHz. No es poden sumar millores de files diferents.

Les proves reutilitzen les mateixes veus amb una realització sintètica per fitxer i condició. La validació externa continua pendent. Amb 18 positius, el rendiment pot variar molt. El detector V3 encara es basa en l’energia. No s’ha entrenat cap reconeixedor de fonemes ni es calcula la relació senyal-soroll real sense un senyal de referència.
