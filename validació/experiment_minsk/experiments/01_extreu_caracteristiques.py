"""Extreu les característiques per tasca de VOC-ALS (privat) i de Minsk (públic).

Sortides:
- data/privat/vocals_dsp_clean.pkl, vocals_dsp_augment.pkl (només ELA), vocals_praat.pkl
- data/processed/minsk_dsp_{native,match}.pkl, minsk_praat_{native,8k}.pkl
Només s'imprimeixen recomptes agregats.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import joblib  # noqa: E402
import pandas as pd  # noqa: E402

from common import PRIV, ROOT, TASKS, minsk_table, setup_dirs, vocals_dir, vocals_table  # noqa: E402
from features import dsp_task, praat_task  # noqa: E402

PROC = ROOT / "data" / "processed"
N_JOBS = 6


def _dsp(pid, path, task, band, scene, crop=None):
    return {"ID": pid, **dsp_task(path, task, band=band, scene=scene, crop=crop)}


def _praat(pid, path, task, to8k, crop=None):
    return {"ID": pid, "task": task, **praat_task(path, to8k=to8k, crop=crop)}


def run(jobs, fn, dest):
    if dest.exists():
        print("ja existeix", dest.name)
        return
    rows = joblib.Parallel(n_jobs=N_JOBS)(joblib.delayed(fn)(*j) for j in jobs)
    pd.DataFrame(rows).to_pickle(dest)
    print(dest.name, len(rows), "files", flush=True)


def main():
    setup_dirs()
    PROC.mkdir(parents=True, exist_ok=True)
    # Minsk
    m = minsk_table()
    mj = [(k, p, t) for k, pa, pi in zip(m.key, m.path_a, m.path_i)
          for p, t in ((pa, "phonationA"), (pi, "phonationI"))]
    for band in ("native", "match"):
        run([(k, p, t, band, "clean") for k, p, t in mj], _dsp, PROC / f"minsk_dsp_{band}.pkl")
    for to8k, name in ((False, "native"), (True, "8k")):
        run([(k, p, t, to8k) for k, p, t in mj], _praat, PROC / f"minsk_praat_{name}.pkl")
    # Protocol harmonitzat (segment central de 4 s; Minsk amb banda de 8 kHz)
    run([(k, p, t, "match", "clean", 4.0) for k, p, t in mj], _dsp, PROC / "minsk_dsp_match_4s.pkl")
    run([(k, p, t, True, 4.0) for k, p, t in mj], _praat, PROC / "minsk_praat_8k_4s.pkl")
    # VOC-ALS (privat)
    d = vocals_dir()
    v = vocals_table()
    vj = [(sid, d / f"{sid}_{t}.wav", t) for sid in v.ID for t in TASKS]
    assert all(p.exists() for _, p, _ in vj)
    run([(s, p, t, "native", "clean") for s, p, t in vj], _dsp, PRIV / "vocals_dsp_clean.pkl")
    als = set(v.loc[v.Category.eq("ALS") & v.Q3_Swallowing.notna(), "ID"])
    run([(s, p, t, "native", "augment") for s, p, t in vj if s in als], _dsp, PRIV / "vocals_dsp_augment.pkl")
    run([(s, p, t, False) for s, p, t in vj if t in ("phonationA", "phonationI")], _praat,
        PRIV / "vocals_praat.pkl")
    vow = [(s, p, t) for s, p, t in vj if t in ("phonationA", "phonationI")]
    run([(s, p, t, "native", "clean", 4.0) for s, p, t in vow], _dsp, PRIV / "vocals_dsp_4s.pkl")
    run([(s, p, t, False, 4.0) for s, p, t in vow], _praat, PRIV / "vocals_praat_4s.pkl")
    for f in PRIV.iterdir():
        f.chmod(0o600)


if __name__ == "__main__":
    main()
