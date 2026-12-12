"""Reajusta el model amb dades augmentades per a una demostració de recerca opcional i independent."""
import joblib
import numpy as np
import pandas as pd
from experiments.audio_compare import select
from experiments.audio_stress import ROOT, Path, vf


def main():
    directory, = Path('data/ELA').glob('*VOC-ALS*')
    raw,_ = vf._load_vocals_excel(directory/'VOC-ALS.xlsx')
    als = raw.loc[raw.Category.eq('ALS') & raw.Q3_Swallowing.notna()]
    records = [pd.read_pickle(ROOT/f'V0_{s}.pkl') for s in ('clean','augment')]
    assert all(list(d.ID)==list(als.ID) and d.ID.is_unique for d in records)
    cols = list(records[0].columns[1:])
    assert len(cols)==59 and all(k.startswith(('ddk_', 'vowel_')) for k in cols)
    x, aug = [d[cols].to_numpy(float) for d in records]
    y = (als.Q3_Swallowing<=2).to_numpy(int)
    model = select(x,y,np.arange(len(y)),aug)
    joblib.dump(dict(model=model,cols=cols,librosa=False),'data_proc/models/app/voice_aug.joblib')


if __name__=='__main__':
    main()
