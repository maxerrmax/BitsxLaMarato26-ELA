"""
app.py - Tauler (Streamlit) del Repte 1: "Menjar i respirar amb seguretat".

Model clínic i multiestat de experiments.export_app, amb comparadors de src.train_final.
Us (des de l'arrel, despres d'executar python -m src.train_final --app-only):
    pip install streamlit
    streamlit run src/app.py
Model per defecte: data_proc/models/final_models.joblib (o variable d'entorn MODEL_ELA).
EINA DE RECERCA: no validada per a decisions cliniques. Mai amb dades reals de pacients a la pantalla d'una demo.
"""
from __future__ import annotations

import os
import sys

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.features_pipeline import cif  # noqa: E402
from src.inference import MODELS, predict_voice, vf
from src.state_inference import predict_states

RUTA = os.environ.get("MODEL_ELA", os.path.join(ROOT, "data_proc", "models", "final_models.joblib"))
OBJECTIUS = {
    "Procediment: gastrostomia vs VNI": ("joint_proc", "Gastrostomia", "VNI"),
    "Necessitat: deglució ≤2 vs capacitat vital <50%": ("joint_nec", "Deglució ≤2", "CV <50%"),
}
COLORS = ["#1a9850", "#4575b4", "#d73027"]
INDIV = {"joint_proc": ("gastro_proc", "vni_proc"), "joint_nec": ("deglucio2", "vc50")}

st.set_page_config(page_title="ELA · Menjar i respirar", layout="wide")


@st.cache_resource
def carrega(ruta: str):
    # train_final.py s'executa com a script: la classe MonotonicCompetingHGB queda desada com a __main__.*
    try:
        from src import train_final

        setattr(sys.modules["__main__"], "MonotonicCompetingHGB", train_final.MonotonicCompetingHGB)
    except Exception:  # noqa: BLE001  (els models conjunts no la necessiten)
        pass
    return joblib.load(ruta)


def predictors(v: dict, feats: list[str]) -> pd.DataFrame:
    """Construeix els predictors del paquet a partir de les dades de la consulta."""
    nan = np.nan
    f = dict.fromkeys(feats, nan)
    for k in ("Q1_Speech", "Q2_Salivation", "Q3_Swallowing", "Q4_Handwriting", "Q6_Dressing_and_Hygiene",
              "Q7_Turning_in_Bed", "Q8_Walking", "Q9_Climbing_Stairs", "disp", "R_2_Orthopnea",
              "edat", "home", "inici_bulbar", "mesos_inici", "retard_diag", "riluzole", "el_escorial_def",
              "resp_rate", "pulse", "creatinine", "albumin", "bicarbonate", "chloride", "hemoglobin"):
        f[k] = v.get(k, nan)
    f["bulbar3"] = f["Q1_Speech"] + f["Q2_Salivation"] + f["Q3_Swallowing"]
    f["motor"] = sum(f[k] for k in ("Q4_Handwriting", "Q6_Dressing_and_Hygiene", "Q7_Turning_in_Bed",
                                    "Q8_Walking", "Q9_Climbing_Stairs"))
    f["bulbar_ratio"] = f["bulbar3"] / (f["bulbar3"] + f["motor"] + 1e-6)
    mi = f["mesos_inici"]
    f["dfs_inici"] = (32.0 - f["bulbar3"] - f["motor"]) / mi if mi and mi > 1 else nan
    f["escala_R"] = 1.0

    vc_L, vc_pct = v.get("vc_L", nan), v.get("vc_pct", nan)
    svc = v.get("svc", False)
    for pre in (("vc",) if svc else ("fvc", "vc")):
        f[f"{pre}_L"], f[f"{pre}_pct"] = vc_L, vc_pct
        f[f"dies_{pre}"] = 0.0 if np.isfinite(vc_L) or np.isfinite(vc_pct) else nan
        if v.get("vc_L_inicial") and np.isfinite(vc_L):
            f[f"{pre}_rel"] = vc_L / v["vc_L_inicial"]
    f["es_svc"] = float(svc) if np.isfinite(f["dies_vc"]) else nan

    pes, pes0, alc = v.get("pes_kg", nan), v.get("pes_kg_inicial"), v.get("alcada_cm")
    f["pes_kg"] = pes
    if pes0 and np.isfinite(pes):
        f["pes_canvi_pct"] = f["bmi_canvi_pct"] = 100.0 * (pes - pes0) / pes0
    if alc and np.isfinite(pes):
        f["bmi"] = pes / (alc / 100.0) ** 2
    if np.isfinite(f["bicarbonate"]) and np.isfinite(f["chloride"]) and f["chloride"] > 0:
        f["bicarb_chlor_ratio"] = f["bicarbonate"] / f["chloride"]

    dm = v.get("prev_mesos")
    if dm and dm >= 1:
        def pend(actual, anterior):
            return (actual - anterior) / dm if anterior is not None and np.isfinite(anterior) and np.isfinite(actual) else nan

        f["pend_bulbar"] = pend(f["bulbar3"], v.get("prev_bulbar3"))
        f["pend_motor"] = pend(f["motor"], v.get("prev_motor"))
        f["pend_Q3"] = pend(f["Q3_Swallowing"], v.get("prev_Q3"))
        f["pend_disp"] = pend(f["disp"], v.get("prev_disp"))
        f["pend_vc_L"] = pend(vc_L, v.get("prev_vc_L"))
        if not svc:
            f["pend_fvc_L"] = f["pend_vc_L"]
        if v.get("prev_pes_kg") and np.isfinite(pes):
            f["pend_pes_pct"] = 100.0 * (pes - v["prev_pes_kg"]) / (pes0 or v["prev_pes_kg"]) / dm
        if dm * 30.44 <= 120:
            f["pend_bulbar_90d"], f["pend_motor_90d"], f["pend_vc_90d"] = f["pend_bulbar"], f["pend_motor"], f["pend_vc_L"]
            f["accel_bulbar"] = f["accel_motor"] = 0.0 if np.isfinite(f["pend_bulbar"]) else nan
    return pd.DataFrame([f])[feats].astype(float)


def corbes(model, X: pd.DataFrame, feats: list[str], H: int, noms: list[str]) -> pd.DataFrame:
    c = cif(model, X, feats, n_classes=4, H=H)[0]
    out = pd.DataFrame({"mes": np.arange(H + 1)})
    for k, nom in enumerate(noms, start=1):
        out[nom] = np.concatenate([[0.0], c[:, k]])
    return out


# ------------------------------------------------------------------ UI
if st.sidebar.radio("Mòdul", ["Evolució", "Veu"]) == "Veu":
    from tempfile import TemporaryDirectory
    from pathlib import Path
    st.title("Veu i deglució")
    st.write("Cribratge experimental de Q3 ≤ 2 en el moment de la gravació. "
             "La veu no modifica la predicció longitudinal de PRO-ACT.")
    st.caption("VOC-ALS · 102 participants amb ELA, 18 positius. El soroll de mòbil es va simular. "
               "Sense validació externa. Utilitzeu només àudios de demostració en local.")
    if not (MODELS/"voice_aug.joblib").exists():
        st.info("Cal preparar els models amb python -m experiments.voice_local")
        st.stop()
    with st.form("wav"):
        recordings = {}
        cols = st.columns(2)
        for task in vf.VOWEL_TASKS + vf.DDK_TASKS:
            label = task.replace("phonation","Vocal ").replace("rhythm","Ritme ")
            recordings[task] = cols[int(task in vf.DDK_TASKS)].file_uploader(label,type="wav")
        run = st.form_submit_button("Analitza les vuit gravacions")
    if run:
        if not all(recordings.values()):
            st.warning("Falten gravacions. Calen les cinc vocals i els tres ritmes.")
            st.stop()
        import hashlib
        if len({hashlib.sha256(f.getbuffer()).digest() for f in recordings.values()}) != 8:
            st.warning("S’ha repetit una gravació. Cal un àudio diferent per a cada tasca.")
            st.stop()
        try:
            with TemporaryDirectory() as tmp:
                paths = {task:Path(tmp)/(task+".wav") for task in recordings}
                for task, path in paths.items():
                    path.write_bytes(recordings[task].getbuffer())
                result = predict_voice(paths, robust=True)
            st.metric("Puntuació V5 per a Q3 ≤ 2",f"{result['current_q3_le_2_score']:.2f} / 1")
            st.caption("Una puntuació més alta indica més semblança amb el grup Q3 ≤ 2. "
                       "No determina un diagnòstic ni la data d’una gastrostomia.")
            st.dataframe(pd.DataFrame(result["quality"]).T)
        except (ValueError, EOFError, OSError, RuntimeError):
            st.error("No s’han pogut processar les gravacions. Comproveu el format WAV i el nivell de veu.")
    st.stop()

pilot = carrega(str(MODELS/"clinical.joblib")) if (MODELS/"clinical.joblib").exists() else None
try:
    B = carrega(RUTA)
except FileNotFoundError:
    if not pilot:
        st.error("Falta el model clínic. Executa python -m experiments.export_app.")
        st.stop()
    B = dict(features=pilot["features"], H=12, joint={})
FEATS, H = list(B["features"]), int(B["H"])
CLINIC = "XGBoost clínic · 53 variables"

st.title("Menjar i respirar amb seguretat")
st.caption("Per a cada visita: probabilitat que el primer esdeveniment dels propers 12 mesos sigui la nutrició, "
           "la respiració o la mort. Models entrenats amb PRO-ACT (pacients d'assaig clínic). "
           "Eina de recerca, no validada per a decisions clíniques.")

with st.sidebar:
    st.header("Visita d'avui")
    nom_obj = st.radio("Què vols predir", list(OBJECTIUS), index=0)
    obj, nom_nut, nom_resp = OBJECTIUS[nom_obj]
    disponibles = ([CLINIC] if pilot else []) + [m for m in ("hgb", "xgb", "spline_gam") if m in B["joint"].get(obj, {})]
    nom_model = st.selectbox("Model", disponibles, index=0,
                             help="El model clínic usa seguiment comú i un marge de 60 dies per a la mort. Els altres són comparadors històrics.")
    clinical = nom_model == CLINIC
    if clinical:
        FEATS = pilot["features"]
    else:
        st.caption("Comparador històric · 58 variables · seguiment original")
    c1, c2 = st.columns(2)
    edat = c1.number_input("Edat", 18, 100, 60)
    sexe = c2.selectbox("Sexe", ["Home", "Dona"])
    inici = st.selectbox("Lloc d'inici", ["Espinal", "Bulbar"])
    mesos_inici = st.number_input("Mesos des de l'inici dels símptomes", 0.0, 240.0, 18.0)
    retard = np.nan if clinical else st.number_input("Retard diagnòstic (mesos)", 0.0, 120.0, 9.0)
    riluzole = np.nan if clinical else st.checkbox("Pren riluzole", True)
    prior = st.checkbox("Ja hi ha hagut gastrostomia o VNI" if obj=="joint_proc" else
                        "Ja hi ha hagut deglució ≤ 2 o capacitat vital < 50%")

    st.subheader("ALSFRS-R (0–4)")
    items = [("Q1_Speech", "1 Parla"), ("Q2_Salivation", "2 Salivació"), ("Q3_Swallowing", "3 Deglució"),
             ("Q4_Handwriting", "4 Escriptura"), ("Q6_Dressing_and_Hygiene", "6 Vestir-se"),
             ("Q7_Turning_in_Bed", "7 Girar-se al llit"), ("Q8_Walking", "8 Caminar"),
             ("Q9_Climbing_Stairs", "9 Escales"), ("disp", "10 Dispnea"), ("R_2_Orthopnea", "11 Ortopnea")]
    v: dict = {}
    cols = st.columns(2)
    for i, (k, et) in enumerate(items):
        v[k] = float(cols[i % 2].select_slider(et, options=[0, 1, 2, 3, 4], value=3 if k in ("Q8_Walking", "Q9_Climbing_Stairs") else 4))

    st.subheader("Respiració i pes")
    v["svc"] = st.selectbox("Tipus de mesura de capacitat vital",["FVC","SVC"])=="SVC"
    vc_pct = st.number_input("Capacitat vital, FVC o SVC (% predit; 0 = no feta)", 0.0, 200.0, 0.0, 1.0)
    vc_L = st.number_input("Capacitat vital (litres; 0 = no feta)", 0.0, 8.0, 0.0, 0.1)
    vc_L0 = st.number_input("Capacitat vital a la primera visita (litres)", 0.0, 8.0, 0.0, 0.1)
    pes = st.number_input("Pes avui (kg)", 0.0, 200.0, 0.0, 0.5)
    pes0 = st.number_input("Pes a la primera visita (kg)", 0.0, 200.0, 0.0, 0.5)
    alc = None if clinical else st.number_input("Alçada (cm)", 0.0, 220.0, 0.0, 1.0)

    with st.expander("Constants i analítica (opcional)"):
        rr = st.number_input("Freqüència respiratòria (/min)", 0.0, 60.0, 0.0)
        bic = st.number_input("Bicarbonat (mmol/L)", 0.0, 50.0, 0.0)
        clo = st.number_input("Clorur (mmol/L)", 0.0, 130.0, 0.0)
        alb = st.number_input("Albúmina (g/L)", 0.0, 65.0, 0.0)
        cre = st.number_input("Creatinina (µmol/L)", 0.0, 300.0, 0.0)

    with st.expander("Visita anterior (opcional)"):
        prev = st.checkbox("Tinc dades de la visita anterior")
        if prev:
            v["prev_mesos"] = st.number_input("Fa quants mesos?", 1.0, 24.0, 3.0)
            v["prev_bulbar3"] = float(st.number_input("Ítems 1–3 sumats aleshores", 0, 12, 12))
            v["prev_motor"] = float(st.number_input("Ítems 4, 6–9 sumats aleshores", 0, 20, 18))
            v["prev_Q3"] = float(st.number_input("Ítem 3 aleshores", 0, 4, 4))
            v["prev_disp"] = float(st.number_input("Ítem 10 aleshores", 0, 4, 4))
            pv = st.number_input("Capacitat vital aleshores (litres; 0 = no)", 0.0, 8.0, 0.0, 0.1)
            pp = st.number_input("Pes aleshores (kg; 0 = no)", 0.0, 200.0, 0.0, 0.5)
            v["prev_vc_L"] = pv or np.nan
            v["prev_pes_kg"] = pp or None

nz = lambda x: x if x else np.nan  # noqa: E731
v.update({"edat": float(edat), "home": 1.0 if sexe == "Home" else 0.0, "inici_bulbar": 1.0 if inici == "Bulbar" else 0.0,
          "mesos_inici": mesos_inici, "retard_diag": retard, "riluzole": float(riluzole),
          "vc_pct": nz(vc_pct), "vc_L": nz(vc_L), "vc_L_inicial": vc_L0 or None,
          "pes_kg": nz(pes), "pes_kg_inicial": pes0 or None, "alcada_cm": alc or None,
          "resp_rate": nz(rr), "bicarbonate": nz(bic), "chloride": nz(clo), "albumin": nz(alb), "creatinine": nz(cre)})

ja = []
if prior or v.get("prev_Q3",4) <= (1 if obj=="joint_proc" else 2):
    ja.append("antecedent d’un dels esdeveniments")
if obj == "joint_proc" and v["Q3_Swallowing"] <= 1:
    ja.append("l'ítem 3 ≤ 1 ja compta com a gastrostomia")
if obj == "joint_nec" and v["Q3_Swallowing"] <= 2:
    ja.append("l'ítem 3 ≤ 2 ja és el criteri de necessitat nutricional")
if obj == "joint_nec" and np.isfinite(v["vc_pct"]) and v["vc_pct"] < 50:
    ja.append("la capacitat vital < 50% ja és el criteri de necessitat respiratòria")
if ja:
    st.warning("Aquest pacient ja ha arribat a un dels esdeveniments (" + "; ".join(ja) + "): el model és per a qui encara no hi ha arribat.")
    st.stop()
if obj=="joint_nec" and not np.isfinite(v["vc_pct"]):
    st.info("Cal informar la capacitat vital en percentatge per comprovar si ja s’ha assolit el llindar.")
    st.stop()

model = pilot["models"][obj]["clinical"] if clinical else B["joint"][obj][nom_model]
noms = [nom_nut, nom_resp, "Mort"]
X = predictors(v, FEATS)
cf = corbes(model, X, FEATS, H, noms)
r6, r12 = cf.set_index("mes").loc[6], cf.set_index("mes").loc[12]
resp_abans = r12[nom_resp] / max(r12[nom_nut] + r12[nom_resp], 1e-9)

vista = st.radio("Vista", ["Professional", "Pacient i família"], horizontal=True)
m1, m2, m3, m4 = st.columns(4)
m1.metric(f"{nom_nut} primer · 12 m", f"{r12[nom_nut]:.0%}", f"{r6[nom_nut]:.0%} a 6 m", delta_color="off")
m2.metric(f"{nom_resp} primer · 12 m", f"{r12[nom_resp]:.0%}", f"{r6[nom_resp]:.0%} a 6 m", delta_color="off")
m3.metric("Mort abans · 12 m", f"{r12['Mort']:.0%}")
m4.metric("La respiració arriba abans", f"{resp_abans:.0%}", "entre els que en tindran un", delta_color="off")

if vista == "Professional":
    st.caption("El risc de mort primer és sensible al seguiment disponible després de l’última visita.")
    if clinical:
        _, both, _ = predict_states(pilot["models"][obj]["states"],X,FEATS)
        st.metric("Tots dos esdeveniments en 12 mesos",f"{both[0,-1]:.0%}")
        st.caption("Estimació exploratòria independent del model de cinc estats. "
                   "No se suma a les probabilitats anteriors ni estima la data òptima d’intervenció.")
    a, b = st.columns([3, 2])
    with a:
        st.subheader("Incidència acumulada del primer esdeveniment")
        st.line_chart(cf.set_index("mes")[noms], color=COLORS)
    with b:
        st.subheader("Què mou el risc a 12 mesos")
        canvis = [("Deglució −1", {"Q3_Swallowing": max(v["Q3_Swallowing"] - 1, 0)}),
                  ("Parla −1", {"Q1_Speech": max(v["Q1_Speech"] - 1, 0)}),
                  ("Dispnea −1", {"disp": max(v["disp"] - 1, 0)})]
        if np.isfinite(v["vc_pct"]) and v["vc_pct"] > 10:
            d_vc = {"vc_pct": v["vc_pct"] - 10}
            if np.isfinite(v["vc_L"]):  # els litres baixen en la mateixa proporció
                d_vc["vc_L"] = v["vc_L"] * (v["vc_pct"] - 10) / v["vc_pct"]
            canvis.append(("Capacitat vital −10 punts", d_vc))
        if np.isfinite(v["pes_kg"]) and v["pes_kg"] > 3 and v.get("pes_kg_inicial"):
            canvis.append(("Pes −3 kg", {"pes_kg": v["pes_kg"] - 3}))
        # Models individuals monotònics (empitjorar mai baixa el risc): més clars per a "què passaria si"
        ind = {nom_nut: INDIV[obj][0], nom_resp: INDIV[obj][1]}
        mono = {k: B.get("individual", {}).get(t, {}).get("hgb_mono") for k, t in ind.items()}
        if clinical or all(m is not None for m in mono.values()):
            def risc12(vv):
                Xv = predictors(vv, FEATS)
                if clinical:
                    p = cif(model,Xv,FEATS,n_classes=4,H=H)[0,11]
                    return {nom_nut:p[1],nom_resp:p[2]}
                return {k: cif(m, Xv, FEATS, n_classes=3, H=H)[0, 11, 1] for k, m in mono.items()}
            base12 = risc12(v)
            files = []
            for et, d in canvis:
                r2 = risc12({**v, **d})
                files.append({"Si a la propera visita…": et, **{k: r2[k] - base12[k] for k in mono}})
            st.dataframe(pd.DataFrame(files).set_index("Si a la propera visita…").style.format("{:+.1%}"))
            st.caption("Canvi del risc a 12 mesos " + ("del model conjunt " if clinical else "dels models monotònics ") + "si només "
                       "canviés aquell valor. És una associació del model, no un efecte causal.")
        else:
            st.caption("Calen els models individuals hgb_mono al paquet per mostrar aquesta taula.")
    with st.expander("Detall"):
        st.write(("Validació creuada en cinc particions d’entrenament. " if clinical else "Avaluació al test històric. ") +
                 "Les variables que no s'entren queden buides i el model les tracta "
                 "com a dada que falta. El rendiment és més baix en pacients d'inici bulbar.")
        st.dataframe(X.T.rename(columns={0: "valor"}).dropna())
else:
    n_n, n_r, n_m = (int(round(100 * r12[k])) for k in noms)
    st.subheader("De cada 100 persones en una situació com la vostra, durant el proper any:")
    st.markdown(f"- 🥣 unes **{n_n}** arribarien primer a la fita de nutrició ({nom_nut})\n"
                f"- 🌬️ unes **{n_r}** arribarien primer a la fita respiratòria ({nom_resp})\n"
                f"- unes **{n_m}** moririen abans de registrar cap de les dues fites\n"
                f"- unes **{max(100 - n_n - n_r - n_m, 0)}** continuarien en seguiment sense cap fita\n")
    st.caption("El recompte és aproximat. La mort abans de les dues fites depèn de quant dura el seguiment.")
    st.caption("Són estimacions de grup, no una predicció segura per a una persona. Parlar-ne amb temps "
               "permet decidir amb calma i en el millor moment.")
