import pandas as pd, glob, os, sys

ruta = sys.argv[1]
fitxers = sorted(glob.glob(os.path.join(ruta, "*.csv"))) if os.path.isdir(ruta) else [ruta]

for f in fitxers:
    print(f"\n=== {os.path.basename(f)}  ({os.path.getsize(f)/1e6:.1f} MB)")
    try:
        if f.lower().endswith(".xlsx"):
            fulls = pd.read_excel(f, sheet_name=None, nrows=200)
        else:
            fulls = {"": pd.read_csv(f, nrows=200, low_memory=False)}
    except Exception as e:
        print(f"  no s'ha pogut llegir: {e}"); continue
    for full, df in fulls.items():
        if full: print(f"  --- full: {full}")
        if not f.lower().endswith(".xlsx"):
            n = sum(1 for _ in open(f, encoding="utf-8", errors="ignore")) - 1
            print(f"  files: {n}")
        for c in df.columns:
            print(f"  {c}: {df[c].dtype}, {df[c].nunique()} valors únics, "
                  f"{df[c].isna().mean():.0%} buits (en 200 files)")