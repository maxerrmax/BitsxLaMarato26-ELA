# Metodologia: etiquetatge amb regles vs predicció futura (prevenció de fuites)

## Pregunta habitual del jurat
> *Si etiquetem les dades amb regles deterministes (`if Q5b or Q3 <= 1`, `if Q3 <= 2`, `if pes <= -5%`), no serà massa fàcil per al model aprendre-ho? Per què no usar directament les regles `if` com a model?*

La resposta clau és la diferència entre **detectar el present** i **predir el futur**:

## 1. Per què no podem usar directament els `if`?
Les regles `if` (`Q5b` o `Q3 <= 1` per a `gastro_proc`; `Q3 <= 2` per a `deglucio2`; pèrdua `>= 5%` per a `pes5`) només serveixen per saber **si l'esdeveniment ja ha passat avui**.

- **En el moment de la predicció (visita *landmark* `L`), la regla `if` sempre és FALSA:** excloem totes les visites on l'esdeveniment ja s'ha complert (`L <= tlo` i `L < T_ev`).
- **Exemple clínic:** un pacient arriba avui a consulta amb `Q3 = 4` (empassa bé) i `-1%` de pes. La regla `if` només pot dir *«encara no»*; no pot estimar si d'aquí a 6 o 12 mesos tindrà un 5% o un 65% de risc de necessitar gastrostomia ni si morirà abans.
- **Què aprèn el model:** el model no aprèn la regla `if`, sinó la **trajectòria futura** a partir de la informació acumulada fins a `L` (edat, inici bulbar, parla `Q1`, salivació `Q2`, funció motora, FVC, pes, pendents passats…) per estimar una probabilitat calibrada (incidència acumulada amb riscos competitius) a **3, 6 i 12 mesos**.

## 2. Quan sí que seria fuga i com ho evitem
- **Fuga real (evitada):** si incloguéssim `Q5a`/`Q5b` o `R_3` com a predictors, o si admetéssim visites on la regla ja s'ha complert, el model aprendria la regla directament i donaria un AUC artificial proper a `1.0`. Als nostres pipelines (`src/02_model.py`, `src/02a_nutricio.py`, `src/mn5_nutricio_benchmark.py`):
  - `Q5a`, `Q5b` i `R_3` estan **exclosos** dels predictors.
  - Tots els pendents i estadístics es calculen **estrictament amb visites `<= L`**.
  - Només s'inclouen *landmarks* anteriors a l'esdeveniment i anteriors a la mort.
  - La partició `train` (5 folds) / `test` (20% *hold-out*) és estrictament **per pacient (`subject_id`)**.
- **Proximitat al llindar (informació clínica real, no fuga):** per a `deglucio2` (`Q3 <= 2`) o `pes5` (`-5%`), saber que avui el pacient és a `Q3 = 3` o a `-4.5%` de pes és informació real de consulta, però facilita especialment la predicció a curt termini (3 mesos). Per això:
  - Avaluem sempre a **3, 6 i 12 mesos** (no només a curt termini).
  - Comparem les etiquetes de **necessitat** (`deglucio2`, `pes5`) amb l'etiqueta de **procediment** (`gastro_proc`, refinada amb dates exactes d'`ADVERSEEVENTS` que no depenen d'un sol ítem).
  - Reportem calibració (decils vs Aalen–Johansen) i anàlisi per subgrups (bulbar vs no bulbar, sexe, escala ALSFRS-R vs antiga, progressió ràpida vs lenta).
