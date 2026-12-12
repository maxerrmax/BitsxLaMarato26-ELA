"""Prova el paquet local amb les entrades sintètiques de Streamlit. No obre dades."""
from pathlib import Path
import joblib
import pandas as pd
from streamlit.testing.v1 import AppTest
from src.train_final import FEATS, FEATURE_SET, MonotonicCompetingHGB


def main():
    package = joblib.load("data_proc/models/final_models.joblib")
    assert package["features"]==FEATS and package["feature_set"]==FEATURE_SET
    print("Paquet verificat", flush=True)
    app = AppTest.from_file(str(Path("src/app.py").resolve()),default_timeout=180).run()
    assert not app.exception and not app.error
    print("Arrencada correcta", flush=True)
    rows = []
    def control(widgets, label):
        return next(w for w in widgets if w.label == label)

    for obj in control(app.radio,"Què vols predir").options:
        control(app.radio,"Què vols predir").set_value(obj).run()
        assert not app.exception and not app.error
        if obj.startswith("Necessitat"):
            assert not app.metric and app.info
            next(w for w in app.number_input if w.label.startswith("Capacitat vital,")).set_value(80.).run()
        names = control(app.selectbox,"Model").options
        assert len(names)==4 and names[0].startswith("XGBoost clínic")
        for model in names:
            control(app.selectbox,"Model").set_value(model).run()
            clinical = model == names[0]
            assert not app.exception and not app.error and len(app.metric)==4+clinical
            assert len(app.dataframe)>=2
            rows.append(dict(objectiu=obj,model=model,variables=53 if clinical else len(FEATS),
                             indicadors=len(app.metric),taules=len(app.dataframe)))
            print("Combinacions verificades",len(rows),flush=True)
    control(app.selectbox,"Model").set_value(names[0]).run()
    control(app.radio,"Vista").set_value("Pacient i família").run()
    assert not app.exception and not app.error
    next(w for w in app.checkbox if w.label.startswith("Ja hi ha")).check().run()
    assert app.warning and not app.metric
    control(app.radio,"Mòdul").set_value("Veu").run()
    assert not app.exception and len(app.get("file_uploader"))==8
    app.button[0].click().run()
    assert app.warning and not app.exception
    out = Path("results/audit")
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame(rows).to_csv(out/"app_local.tsv",sep="\t",index=False)
    print("Streamlit OK",len(rows),"combinacions i vista familiar")


if __name__=="__main__":
    main()
