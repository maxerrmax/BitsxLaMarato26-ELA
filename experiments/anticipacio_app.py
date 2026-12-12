"""Execució des de l'arrel amb python -m experiments.anticipacio_app. Només data_proc/train."""
from pathlib import Path
from importlib.metadata import version
import platform

import numpy as np
import pandas as pd

from experiments.exp5_bulbar import BASE
from experiments.exp5_intervals import auc_samples
from experiments.exp6_data import joint_landmarks, transition_data
from experiments.exp6_states import fit_states
from src import features_pipeline as fp
from src.state_inference import predict_states

OUT = Path("results/anticipacio_app")
LABS = ["creatinine", "pend_creatinine", "albumin", "bicarbonate", "pend_bicarbonate",
        "chloride", "hemoglobin", "bicarb_chlor_ratio"]
FORM = [c for c in BASE if c not in LABS]
MODELS = ["actual", "sense_analitiques"]


def validation_views(va):
    api = va.copy()
    api[LABS] = np.nan
    demo = api.copy()
    demo[["fvc_L", "fvc_rel", "pend_fvc_L", "vc_L", "vc_rel", "pend_vc_L",
          "pend_vc_90d", "resp_rate", "pend_resp_rate", "pulse"]] = np.nan
    demo["vc_pct"] = demo["fvc_pct"]
    # La demo només aporta FVC percentual. Una lectura només en litres desapareix.
    demo["dies_fvc"] = demo.dies_fvc.where(demo.fvc_pct.notna())
    demo["dies_vc"] = demo["dies_fvc"]
    demo["es_svc"] = np.where(demo.fvc_pct.notna(), 0., np.nan)
    return {"api": api, "demo": demo}


def training_frame(bundle, target):
    d = joint_landmarks(bundle, target).sort_values(["subject_id", "L"]).reset_index(drop=True)
    transition_data(bundle, d, target)
    assert d.subject_id.map(bundle["pac"].fold).eq(d.fold).all()
    ae = d.subject_id.map(bundle["t_ae_gastro"])
    # Subanàlisi de casos amb registre datat dins la finestra, encara que la fita
    # inferida sigui anterior. Els controls han de continuar lliures als 6 mesos.
    d["ae_6"] = ae.gt(d.L) & ae.le(d.L + 6 * fp.MES)
    return d


def cross_validate(d, target):
    scenarios = {"api": {}, "demo": {}}
    for fold in range(5):
        tr = d[d.fold != fold]
        va = d[d.fold == fold].copy()
        assert len(va) and not set(tr.subject_id).intersection(va.subject_id)
        views = validation_views(va)
        for name, features in zip(MODELS, [BASE, FORM]):
            model = fit_states(tr, features)
            for scene, view in views.items():
                pred, both, _ = predict_states(model, view, features)
                for key, values in [("nut", pred[:, 5, 1]), ("resp", pred[:, 5, 2]),
                                    ("nut12", pred[:, 11, 1]), ("resp12", pred[:, 11, 2]),
                                    ("ordre", pred[:, 11, 2] / pred[:, 11, 1:3].sum(1)),
                                    ("tots_dos", both[:, 11])]:
                    scenarios[scene].setdefault((name, key), np.empty(len(d)))[va.index] = values
        print(target, "fold", fold, flush=True)
    return scenarios


def summarize(d, scores, key, group, mask):
    g = d.loc[mask]
    h = 6 if key in ("nut", "resp") else 12
    case = g.causa.eq(1 if key == "nut" else 2) & g["T"].le(h)
    control = g["T"].gt(h)
    if group == "ae_documentat":
        case &= g.ae_6
        control &= ~g.ae_6
    if key == "ordre":
        control = g.causa.eq(1) & g["T"].le(h)
    if key == "tots_dos":
        case = g["next"].isin([1, 2]) & g.after.le(12)
        control = (g["T"].gt(12) | g.causa.eq(3) | g.after.gt(12) | g["next"].eq(3)) & ~case
    known = case | control
    y = case[known].to_numpy()
    patients, idx = np.unique(g.loc[known, "subject_id"], return_inverse=True)
    out = dict(grup=group, metrica=key, visites=len(g), pacients=g.subject_id.nunique(),
               visites_cas=int(case.sum()), pacients_cas=g.loc[case, "subject_id"].nunique(),
               visites_control=int(control.sum()))
    if min(out["pacients_cas"], g.loc[control, "subject_id"].nunique()) < 10:
        return out
    rng = np.random.default_rng(42)
    boot = []
    for batch in range(26):
        # Primera fila unitària per a l'estimació puntual, després 1000 rèpliques aparellades.
        w = (np.ones((1, len(patients)), int) if batch == 0 else
             rng.multinomial(len(patients), np.full(len(patients), 1 / len(patients)), size=40))
        boot.append(np.stack([auc_samples(y, scores[name, key][g.index][known], w[:, idx])
                              for name in MODELS]))
    samples = np.concatenate(boot, axis=1)
    for name, values in zip([*MODELS, "delta"], [*samples, samples[1] - samples[0]]):
        out["auc_" + name] = values[0]
        out["lo_" + name], out["hi_" + name] = np.nanquantile(values[1:], [.025, .975])
    if key in ("nut", "resp") and group != "ae_documentat":
        for name in MODELS:
            ece, pred, obs = fp.calib_ece_aj(scores[name, key][g.index], g, 1 if key == "nut" else 2, h)
            out["ece_" + name], out["pred_" + name], out["observat_aj"] = ece, pred, obs
    return out


def write_summary(report):
    demo = report[report.escenari.eq("demo") & report.objectiu.eq("joint_proc")].set_index(["grup", "metrica"])
    nutrition = demo.loc["global", "nut"]
    early = demo.loc["q3_normal", "nut"]
    documented = demo.loc["ae_documentat", "nut"]
    order = demo.loc["global", "ordre"]
    cols = ["escenari", "objectiu", "grup", "metrica", "pacients_cas", "auc_actual", "auc_sense_analitiques",
            "auc_delta", "lo_delta", "hi_delta", "ece_actual", "ece_sense_analitiques"]
    notes = [
        f"Amb els camps de la demo, l'AUC per a gastrostomia deduïda als sis mesos passa de "
        f"{nutrition.auc_actual:.4f} a {nutrition.auc_sense_analitiques:.4f} en retirar les vuit analítiques. "
        f"L'error de calibratge per decils passa de {nutrition.ece_actual:.4f} a {nutrition.ece_sense_analitiques:.4f}.",
        f"Quan Q3 és 4, el model de 45 variables obté una AUC de {early.auc_sense_analitiques:.3f} "
        f"(IC95% {early.lo_sense_analitiques:.3f}–{early.hi_sense_analitiques:.3f}). "
        f"Hi ha {int(early.pacients_cas)} pacients amb la fita entre {int(early.pacients)} amb visites elegibles.",
        f"En el contrast restringit a casos amb registre datat ({int(documented.pacients_cas)} pacients), "
        f"l'AUC és {documented.auc_sense_analitiques:.3f}. La cobertura del registre és parcial.",
        f"Per a l'ordre als dotze mesos, la diferència d'AUC és {order.auc_delta:+.4f} "
        f"(IC95% {order.lo_delta:+.4f} a {order.hi_delta:+.4f}).",
    ]
    (OUT / "resum.txt").write_text("\n".join(notes) + "\n\n"
        f"Entorn de càlcul: Python {platform.python_version()}, pandas {version('pandas')}, "
        f"NumPy {version('numpy')}, XGBoost {version('xgboost')}.\n"
        "Prediccions dels cinc folds d'entrenament agrupades. Actual = referència de 53 variables. "
        "Sense analítiques = candidat de 45. IC95% per bootstrap de pacients amb models fixos.\n"
        "AUC per causa: casos amb la fita primer a 6 mesos i controls encara lliures de fites als 6 mesos. "
        "Calibratge per decils amb Aalen–Johansen. L'ordre es condiciona a una de les dues fites en 12 mesos.\n"
        "API: analítiques absents. Demo: també s'ometen litres, SVC, pols i freqüència respiratòria. "
        "Per al desenllaç funcional de la demo es requereix una FVC percentual disponible. "
        "És una simulació de disponibilitat de variables sobre visites històriques.\n"
        "AE documentat: casos amb gastrostomia deduïda primer i registre datat dins de sis mesos, "
        "contra visites lliures de fites als sis mesos.\n\n"
        + report[cols].round(4).to_string(index=False) + "\n", encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    b = fp.load_split_bundle("data_proc/train")
    assert b["pac"].index.is_unique and len(b["pac"]) == 7800 and set(b["pac"].fold) == set(range(5))
    frames = {target: training_frame(b, target) for target in ["joint_proc", "joint_nec"]}
    del b
    rows, calibration = [], []
    for target, d in frames.items():
        scenarios = cross_validate(d, target)
        for scene, scores in scenarios.items():
            eligible = np.ones(len(d), bool)
            if scene == "demo" and target == "joint_nec":
                eligible = d.fvc_pct.notna().to_numpy()
            for key in ["nut", "resp", "ordre", "tots_dos"]:
                groups = {"global": eligible}
                if target == "joint_proc" and key == "nut":
                    groups.update(q3_normal=d.Q3_Swallowing.eq(4), ae_documentat=eligible)
                for group, mask in groups.items():
                    rows.append(dict(escenari=scene, objectiu=target, **summarize(d, scores, key, group, mask)))
            for name in MODELS:
                for cause, key in [(1, "nut12"), (2, "resp12")]:
                    risk = scores[name, key][eligible]
                    bins = pd.qcut(risk, 10, labels=False, duplicates="drop")
                    for decile in np.unique(bins):
                        ix = bins == decile
                        group = d.loc[eligible].iloc[ix]
                        observed = fp.aalen_johansen_cif(group["T"], group.causa, event_of_interest=cause, horizon=12)
                        calibration.append(dict(escenari=scene, model=name, target=target, cause=cause,
                                                month=12, decile=int(decile + 1), visits=len(group),
                                                predicted=risk[ix].mean(), observed=observed))
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "metriques.csv", index=False)
    pd.DataFrame(calibration).to_csv(OUT / "calibratge_estats.csv", index=False)
    write_summary(report)


if __name__ == "__main__":
    main()
