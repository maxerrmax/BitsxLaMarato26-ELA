"""Benefici net per visita amb riscos competitius i remostreig per pacient."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.features_pipeline import aalen_johansen_cif
from validació.ablacions.codi.entrena import CACHE, OBJECTIUS

ROOT = Path('validació/corbes_decisio')
PUNTS = (5, 10, 15, 20, 30, 50)
MESOS = (3, 6, 12)


def estimacions(d, mascara, causa, mes, pesos, ids):
    """Incidència d'Aalen–Johansen ponderada i proporció de visites seleccionades."""
    idx = np.flatnonzero(mascara)
    if not len(idx):
        return np.zeros(len(pesos)), np.zeros(len(pesos))
    temps = d['T'].to_numpy()
    idx = idx[np.argsort(temps[idx])]
    t, c = temps[idx], d.causa.to_numpy()[idx]
    inicis = np.r_[0, np.flatnonzero(np.diff(t))+1]
    fins = np.searchsorted(t[inicis], mes, side='right')
    inicis = inicis[:fins]
    w = pesos[:,ids[idx]]
    total = w.sum(axis=1)
    if not fins:
        return np.zeros(len(pesos)), total
    # Retenir el conjunt en risc just abans de cada temps, inclosos els empats.
    exposats = w[:,::-1].cumsum(axis=1)[:,::-1][:,inicis]
    def taxa(mask):
        events = np.add.reduceat(w * (mask & (t <= mes)), inicis, axis=1)
        return events / np.maximum(exposats, 1)
    supervivencia = np.cumprod(1-taxa(c != 0),axis=1)
    abans = np.column_stack([np.ones(len(w)),supervivencia[:,:-1]])
    return (abans * taxa(c == causa)).sum(axis=1), total


def intervals(d, p, k):
    ids, pacients = pd.factorize(d.subject_id)
    n = len(pacients)
    rng = np.random.default_rng(42)
    lots = []
    for _ in range(25):
        w = rng.multinomial(n, np.full(n,1/n), size=40)
        global_aj, total = estimacions(d, np.ones(len(d),bool), k, 6, w, ids)
        resultats = []
        for percent in PUNTS:
            tall = percent/100
            aj, seleccionades = estimacions(d, p >= tall, k, 6, w, ids)
            model = (seleccionades/total)*(aj-tall)/(1-tall)
            tots = (global_aj-tall)/(1-tall)
            resultats.append(np.stack([model,model-tots],axis=1))
        lots.append(np.stack(resultats,axis=1))
    return dict(zip(PUNTS,np.percentile(np.concatenate(lots),[2.5,97.5],axis=0).transpose(1,2,0)))


def corbes(d, p, target, vista, k, mes):
    global_aj = aalen_johansen_cif(d['T'],d.causa,k,mes)
    ic = intervals(d,p,k) if mes == 6 else {}
    for percent in range(5,51):
        tall = percent/100
        sel = p >= tall
        sub = d.loc[sel]
        aj = aalen_johansen_cif(sub['T'],sub.causa,k,mes) if len(sub) else np.nan
        model = sel.mean()*(aj-tall)/(1-tall) if len(sub) else 0
        tots = (global_aj-tall)/(1-tall)
        fila = dict(objectiu=target,vista=vista,causa=k,mes=mes,llindar=percent,
                    pacients=d.subject_id.nunique(),visites=len(d),seleccionades=len(sub),
                    fraccio=sel.mean(),incidencia=global_aj,incidencia_sel=aj,
                    model=model,tots=tots,ningu=0,guany=model-max(0,tots))
        if percent in ic:
            ids = np.arange(len(d))
            comprovacio, total = estimacions(d,sel,k,mes,np.ones((1,len(d))),ids)
            assert total[0] == len(sub)
            if len(sub):
                np.testing.assert_allclose(comprovacio[0],aj,atol=1e-10)
            for nom, (inf,sup) in zip(('model','delta_tots'),ic[percent]):
                fila[nom+'_inf'], fila[nom+'_sup'] = inf,sup
        yield fila


def main():
    files = []
    for target in OBJECTIUS:
        d = pd.read_pickle(CACHE/f'{target}.pkl')
        pred = np.load(CACHE/f'{target}_base.npy')
        assert pred.shape == (2,len(d),3,3) and np.isfinite(pred).all()
        assert d.groupby('subject_id').fold.nunique().max()==1 and set(d.fold)==set(range(5))
        assert np.isfinite(d['T']).all() and (pred>=0).all() and (pred.sum(axis=3)<=1+1e-8).all()
        for i,vista in enumerate(('api','demo')):
            v = d[d.fvc_pct.notna()] if i and target=='joint_nec' else d
            for k in (1,2):
                for h,mes in enumerate(MESOS):
                    files.extend(corbes(v,pred[i,v.index,h,k-1],target,vista,k,mes))
            print(target,vista,flush=True)
    taula = pd.DataFrame(files)
    assert len(taula)==1104
    taula.to_csv(ROOT/'resultats/corbes.tsv',sep='\t',index=False,float_format='%.8f')
    taula[taula.model_inf.notna()].to_csv(ROOT/'resultats/sis_mesos.tsv',sep='\t',index=False,float_format='%.8f')


if __name__ == '__main__':
    main()
