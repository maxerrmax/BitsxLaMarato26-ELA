"""Transformacions aparellades d’àudio en privat, sense participants sintètics ni fitxers WAV nous."""
from pathlib import Path
import zlib
import joblib
import numpy as np
import pandas as pd
from scipy import signal
from src import voice_features as vf

ROOT = Path('data_proc/pilot/audio_stress')
OUT = Path('results/audio_stress')
TASKS = vf.VOWEL_TASKS + vf.DDK_TASKS
SR = vf.TARGET_SR


def distort(x, scene, seed):
    if scene == 'clean':
        return x
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=len(x))
    if scene=='room':
        # Soroll de fons de baixa freqüència i una reflexió retardada.
        noise = signal.lfilter([1],[1,-.95],noise)
        x = x.copy()
        x[960:] += .3*x[:-960].copy()
        db = 10
    elif scene=='band':
        noise = signal.sosfilt(signal.butter(4,4200,'highpass',fs=SR,output='sos'),noise)
        db = 20
    elif scene=='augment':
        noise = signal.lfilter([1],[1,-.75],noise)
        db = rng.uniform(12,24)
    else:
        raise ValueError(scene)
    return (x + noise*np.std(x)/np.std(noise)*10**(-db/20)).astype('f')


def transform(x, mode):
    if mode in ('V1','V6'):
        x = signal.sosfilt(signal.butter(2,60,'highpass',fs=SR,output='sos'),x-x.mean())
    if mode in ('V4','V6'):
        x = signal.resample_poly(signal.resample_poly(x,1,2),2,1)[:len(x)]
    if mode=='V2':
        _,_,s = signal.stft(x,SR,nperseg=512,noverlap=384)
        power = abs(s)**2
        floor = np.quantile(power,.15,axis=1,keepdims=True)
        s *= np.sqrt(np.maximum(.1,1-floor/(power+1e-14)))
        x = signal.istft(s,SR,nperseg=512,noverlap=384)[1][:len(x)]
    return x.astype('f',copy=False)


def extract(path, scene, mode):
    sid, task = path.stem.split('_')
    kind = 'vowel' if task in vf.VOWEL_TASKS else 'ddk'
    x,_ = vf._load_audio_mono(str(path))
    x = distort(x,scene,zlib.crc32((path.stem+scene).encode()))
    x = transform(x,mode)
    threshold = 25.
    if mode=='V3':
        rms = vf._frame_rms(x)
        threshold = float(np.clip(20*np.log10((rms.max()+1e-10)/(np.quantile(rms,.1)+1e-10))-6,12,30))
    return dict(ID=sid,task=task,task_type=kind,**vf.extract_signal(x,kind,activity_db=threshold))


if __name__=='__main__':
    assert not vf._HAS_LIBROSA
    ROOT.mkdir(parents=True,exist_ok=True)
    directory, = Path('data/ELA').glob('*VOC-ALS*')
    raw,_ = vf._load_vocals_excel(directory/'VOC-ALS.xlsx')
    als = raw.loc[raw.Category.eq('ALS') & raw.Q3_Swallowing.notna()]
    assert als.ID.is_unique and len(als)==102
    paths = [directory/f'{sid}_{task}.wav' for sid in als.ID for task in TASKS]
    assert all(p.exists() for p in paths)
    with joblib.Parallel(n_jobs=4) as workers:
        for mode in ('V0','V1','V2','V3','V4','V6'):
            for scene in (['clean','room','band','augment'] if mode in ('V0','V6') else ['clean','room','band']):
                dest = ROOT/f'{mode}_{scene}.pkl'
                if dest.exists():
                    continue
                rows = workers(joblib.delayed(extract)(path,scene,mode) for path in paths)
                data, cols = vf._aggregate_participant_features(pd.DataFrame(rows))
                assert len(cols)==59 and data.ID.to_list()==als.ID.to_list()
                data.to_pickle(dest)
                print(mode,scene,len(data),flush=True)
