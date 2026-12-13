# Experiments

Un script per experiment. S’executen des de l’arrel del repositori amb `python -m experiments.<nom>`. Tots fan servir **només la partició d’entrenament** (7.800 pacients, 5 particions per pacient), llevat d’`exp10_test_app`, l’única avaluació al test reservat, que ja s’ha fet i no es torna a executar. Els resultats agregats van a `results/`; les xifres oficials es recullen a [`results/xifres_presentacio.md`](../results/xifres_presentacio.md) (la lletra és el bloc d’aquell fitxer).

## Model de l’app (cinc estats, 45 variables)

| Script | Què fa | Resultats | Bloc |
|---|---|---|---|
| `exp4_joint.py` | Pilot de riscos competitius: visites i etiquetes del model conjunt | `results/experiments/exp4_joint/` | — |
| `exp6_data.py`, `exp6_states.py`, `exp6_neural.py`, `exp6_compare.py` | Model de Markov de cinc estats contra GRU-D i multitasca | `results/experiments/exp6/` | C, G |
| `anticipacio_app.py` | Model de l’app amb i sense analítiques (camps de l’API i de la demo) | `results/anticipacio_app/` | A |
| `export_app.py` | Crea els paquets que fa servir l’app (`--sense-analitiques`, `--separats`) | `data_proc/models/app/` (privat) | — |
| `exp7_tuning.py` | 36 configuracions d’hiperparàmetres (MareNostrum 5) | `results/exp7_tuning/` | G |
| `exp8_lizio.py` | Comparació amb Lizio 2026 sobre les mateixes visites | `results/exp8_lizio/` | G |
| `exp9_robustesa.py` | Cox per causa, població com PRECISION-ALS i absència d’espirometria | `results/exp9_robustesa/` | J |
| `exp10_test_app.py` | **Test reservat**, una sola avaluació declarada (ja feta) | `results/test_app/` | K |
| `exp11_marginal_r1r2.py` | Risc «en qualsevol ordre» i prova sense R1/R2 | `results/exp11_marginal_r1r2/` | L |
| `exp12_separats.py` | Models separats (un per fita) contra el de cinc estats | `results/exp12_separats/` | M |
| `sens_censura.py` | Sensibilitat a la censura dels intervals solapats | `results/sensibilitat_censura/` | B |
| `joint_calibration.py` | Calibratge dels riscos mensuals competitius | — | — |
| `check_app.py` | Comprovació del paquet de l’app amb entrades sintètiques | — | — |

## Inici bulbar

| Script | Què fa | Resultats | Bloc |
|---|---|---|---|
| `exp5_bulbar.py`, `exp5_intervals.py` | Especialista, pesos, logística i mescles per a bulbars | `results/experiments/exp5_bulbar/` | — |
| `exp13_bulbar_q3.py` | Afegir l’historial de la deglució | `results/exp13_bulbar_q3/` | N |
| `exp14_bulbar_families.py` | Cinc famílies de models en bulbars | `results/exp14_bulbar_families/` | N |
| `exp15_temps_guanyat.py` | Temps d'avís: quants mesos abans avisa el model, contra deglució ≤2 i CV <50% (validació creuada i test, una sola vegada) | `results/exp15_temps_guanyat/` | P |

Les vuit estratègies de mitigació del company són a [`exploracio_bulbar/`](../exploracio_bulbar/), i les ablacions i corbes de decisió del model final, a [`validació/`](../validació/) (bloc O).

## Primeres iteracions (models d’un sol esdeveniment)

| Script | Què fa | Resultats |
|---|---|---|
| `02a_nutricio.py` | Models nutricionals: procediment contra necessitat | `results/nutricio/` |
| `exp1_feature_ablation.py` | Ablació progressiva de variables i auditoria de l’etiquetatge | `results/experiments/exp1_ablation/` |
| `exp2_mn5_cv_benchmark.py`, `exp2_plot_cv_robustness.py` | Famílies explicables, Lizio i Ackrivo, robustesa | `results/experiments/exp2_cv_benchmark/` |
| `exp3_sequence_gru_cv.py` | Model seqüencial (GRU amb atenció) | `results/experiments/exp3_sequence_gru/` (no inclòs al repo) |
| `exp4_fuites_q3.py` | Quant del rendiment ve de Q3, que també defineix l’etiqueta | `results/experiments/exp4_fuites/` |
| `mn5_nutricio_benchmark.py`, `mn5_plot_robustness.py`, `audit_mn5.sh` | Benchmark de nutrició a MareNostrum 5 | `results/nutricio/robustness/` |
| `audit_app.py`, `audit_proact.py`, `audit_figure.py` | Auditories, corba de decisió i sensibilitats de PRO-ACT (bloc E) | `results/audit/`, `results/bulbar/` |

## Veu (VOC-ALS)

| Script | Què fa | Resultats | Bloc |
|---|---|---|---|
| `exp4_voice_benchmark_cv.py` | Benchmark de 7 tasques clíniques amb la veu | `results/voice/` | H |
| `audit_voice.py`, `audit_voice_q3.py` | Validació imbricada, permutacions, DSP i Praat | `results/audit/`, `results/audit_veu/` | H |
| `audio_stress.py`, `audio_quality_audit.py`, `audio_phone.py`, `audio_compare.py` | Prova d’estrès: sala, soroll, mòbil | `results/audio_stress/` | H |
| `audio_export.py`, `voice_local.py` | Model de veu de l’app (V5, amb còpies augmentades) | `results/audit/voice_local.tsv` | H |
| `exp6_voice.py` | Experiment transversal de veu | `results/experiments/exp6/` | — |
| `veu_llindars.py` | Llindars de l’alerta de veu (MDC95 i zona de risc) | `results/veu_llindars/` | H |

## Explicabilitat i documents

| Script | Què fa | Resultats |
|---|---|---|
| `exp7_referencia.py` | Perfil de referència per a les explicacions | `src/interpretabilitat_referencia.json` |
| `exp7_interpretabilitat.py` | Owen contra TreeSHAP i altres mètodes | `results/interpretabilitat/` |
| `exp7_exemples.py`, `exp7_pdf.py` | Exemples fictius, gràfics i PDF | `examples/interpretabilitat/`, `docs/` |
| `guia_facil_pdf.py`, `team_pdf.py` | Guia fàcil i guia de l’equip (PDF) | `docs/` |

`requirements-exp4.txt` i `requirements-exp6.txt` són les dependències d’aquests experiments concrets.
