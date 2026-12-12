"""Canal simulat addicional exclòs de tots els conjunts d’entrenament."""
import zlib
import joblib
import numpy as np
import pandas as pd
from scipy import signal
from scipy.io import wavfile
from experiments.audio_stress import ROOT, TASKS, Path, vf
from src.audio_quality import match_source_band


def phone(path):
    sid, task = path.stem.split('_')
    kind = 'vowel' if task in vf.VOWEL_TASKS else 'ddk'
    sr, samples = wavfile.read(path)
    assert sr==8000
    x = signal.resample_poly(samples.astype('f')/32767,6,1)
    rng = np.random.default_rng(zlib.crc32(('phone'+path.stem).encode()))
    # 48 kHz, atenuació simulada del micròfon, reflexions, brunzit ambiental i soroll blanc.
    x = signal.sosfilt(signal.butter(2,120,'highpass',fs=48000,output='sos'),x)
    wet = x.copy()
    for delay, gain in [(1344,.25),(3792,.15)]:
        wet[delay:] += gain*x[:-delay]
    noise = rng.normal(size=len(x))+.5*np.sin(np.arange(len(x))*2*np.pi*100/48000)
    wet += noise*wet.std()/noise.std()*10**(-rng.uniform(8,18)/20)
    y = signal.resample_poly(wet.astype('f'),1,3)
    return [dict(ID=sid,task=task,task_type=kind,**vf.extract_signal(a,kind))
            for a in (y,match_source_band(y,48000))]


if __name__=='__main__':
    directory, = Path('data/ELA').glob('*VOC-ALS*')
    raw,_ = vf._load_vocals_excel(directory/'VOC-ALS.xlsx')
    als = raw.loc[raw.Category.eq('ALS') & raw.Q3_Swallowing.notna()]
    paths = [directory/f'{sid}_{task}.wav' for sid in als.ID for task in TASKS]
    rows = joblib.Parallel(n_jobs=2)(joblib.delayed(phone)(p) for p in paths)
    ROOT.mkdir(exist_ok=True,parents=True)
    for i,scene in enumerate(('phone','phone_matched')):
        data,_ = vf._aggregate_participant_features(pd.DataFrame([r[i] for r in rows]))
        data.to_pickle(ROOT/f'V0_{scene}.pkl')
