from collections import Counter
from pathlib import Path
import pandas as pd
from src.audio_quality import inspect_wav


if __name__ == '__main__':
    files = sorted(Path('data/ELA').glob('*/*.wav'))
    data = [inspect_wav(path) for path in files]
    warnings = Counter(w for row in data for w in row['warnings'])
    print(len(data),warnings)
    out = Path('results/audio_stress')
    out.mkdir(exist_ok=True,parents=True)
    pd.DataFrame([dict(files=len(data),**{k:warnings[k] for k in
        ('very_short','clipped','low_level','dc_offset','wideband_input')})]).to_csv(
            out/'quality.tsv',sep='\t',index=False)
