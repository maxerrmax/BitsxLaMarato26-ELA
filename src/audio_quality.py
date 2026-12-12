"""Controls tècnics abans de normalitzar. Els avisos no s’han de fer servir com a etiquetes clíniques."""
import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly


def inspect_wav(path):
    sr, raw = wavfile.read(path)
    if not 8000 <= sr <= 96000 or raw.ndim not in (1,2) or not 0 < len(raw) <= 60*sr:
        raise ValueError('Cal un WAV de més de 0 i fins a 60 segons, entre 8 i 96 kHz')
    if raw.ndim==2 and raw.shape[1] not in (1,2):
        raise ValueError('Cal un WAV mono o estèreo')
    x = raw.astype(np.float64)
    if raw.dtype==np.uint8:
        x = (x-128)/128
    elif np.issubdtype(raw.dtype,np.integer):
        x /= float(-np.iinfo(raw.dtype).min)
    if not np.isfinite(x).all():
        raise ValueError('L’àudio conté mostres no finites')
    clipped = float(np.mean(np.abs(x)>=.999))
    if raw.ndim==2:
        x = x.mean(axis=1)
    dc = float(x.mean())
    x -= dc
    rms = float(np.sqrt(np.mean(x*x)))
    if rms<1e-7:
        raise ValueError('El senyal d’àudio és constant')
    width = int(sr*.025)
    if len(x)<width:
        raise ValueError('L’àudio dura menys d’una trama')
    frames = x[:len(x)//width*width].reshape(-1,width)
    level = 10*np.log10(np.mean(frames**2,axis=1)+1e-12)
    contrast = float(np.percentile(level,90)-np.percentile(level,10))
    warnings = []
    if len(x)<.5*sr:
        warnings.append('very_short')
    if clipped>.005:
        warnings.append('clipped')
    if rms<.00316:
        warnings.append('low_level')
    if abs(dc)>.02:
        warnings.append('dc_offset')
    if sr>8000:
        warnings.append('wideband_input')
    return dict(sample_rate=int(sr),seconds=round(len(x)/sr,3),clipped_fraction=clipped,
                rms_dbfs=round(float(20*np.log10(rms)),2),contrast_db=round(contrast,2),
                warnings=warnings)


def match_source_band(y, sr):
    """Ajusta l’amplada de banda a la font de 8 kHz quan l’enregistrament és de banda més ampla."""
    if sr<=8000:
        return y
    return resample_poly(resample_poly(y,1,2),2,1)[:len(y)].astype('f')
