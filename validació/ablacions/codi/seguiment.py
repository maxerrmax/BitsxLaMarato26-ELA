"""Sensibilitat de la variant F a partir de la segona visita elegible."""
import numpy as np
import pandas as pd
from src import features_pipeline as fp
from .avalua import intervals
from .entrena import ARREL, CACHE, OBJECTIUS


def main():
    files = []
    for target in OBJECTIUS:
        # training_frame ordena per pacient i dia abans de desar les etiquetes.
        d = pd.read_pickle(CACHE/f'{target}.pkl')
        sub = d[d.groupby('subject_id').cumcount() >= 1]
        riscos = np.stack([np.load(CACHE/f'{target}_{v}.npy')[0,sub.index,1] for v in ('base','F')])
        for k in (1,2):
            pred = riscos[:,:,k-1]
            inf, sup = intervals(sub, pred, k)[1]
            base, casos = fp.auc_t(pred[0],sub,k,6)
            sense, _ = fp.auc_t(pred[1],sub,k,6)
            files.append(dict(objectiu=target,causa=k,pacients=sub.subject_id.nunique(),
                              visites=len(sub),casos=casos,base=base,sense_evolucio=sense,
                              delta=sense-base,ic_inf=inf,ic_sup=sup))
    pd.DataFrame(files).to_csv(ARREL/'resultats/seguiment.tsv',sep='\t',index=False,float_format='%.6f')


if __name__ == '__main__':
    main()
