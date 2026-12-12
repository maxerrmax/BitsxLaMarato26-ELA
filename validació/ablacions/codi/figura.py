"""Resum de les quatre prediccions a sis mesos amb els camps de l'API."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .entrena import ARREL, OBJECTIUS

files = ['A   Deglució i derivades', 'B   Bloc bulbar', 'C   Espirometria',
         'D   Bloc respiratori', 'E   Tots dos blocs', 'F   Evolució temporal']
titols = ['Deglució ≤ 2','Capacitat vital < 50 %','Gastrostomia inferida','Ventilació inferida']
fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
for i, target in enumerate(OBJECTIUS):
    df = pd.read_table(ARREL/f'resultats/metriques_{target}.tsv')
    for j, fita in enumerate(('nutricio','respiracio')):
        ax = axes[i,j]
        sub = df[(df.vista=='api') & (df.mes==6) & (df.fita==fita)].set_index('variant')
        ref = sub.loc['base','auc']
        ax.set_title(f'{titols[i*2+j]}   ·   AUC inicial {ref:.3f}'.replace('.',','),loc='left',
                     fontsize=13, color='#153853',weight='bold',pad=10)
        ax.axvline(0, color='#62748A', ls='--', lw=1)
        for y, k in enumerate('ABCDEF'):
            r = sub.loc[k]
            color = '#11746B' if r.ic_sup < 0 else '#65748A'
            ax.plot([r.ic_inf, r.ic_sup], [y,y], color=color, lw=2.5)
            ax.scatter(r.delta_auc, y, color=color, s=35,zorder=3)
            ax.text(1.02,y,f'{r.delta_auc:+.3f}'.replace('.',','),transform=ax.get_yaxis_transform(),
                    va='center', color=color, fontsize=11)
        ax.set_yticks(np.arange(6),files if j==0 else list('ABCDEF'))
        ax.set_ylim(5.5,-.5)
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',alpha=.15)
        ax.tick_params(length=0,pad=6)
        ax.xaxis.set_major_formatter(lambda x,pos:f'{x:.2f}'.replace('.',','))
fig.subplots_adjust(left=.22, right=.91, top=.82, bottom=.15, wspace=.37, hspace=.36)
fig.text(.04,.93,'Què passa quan retirem informació del model?',fontsize=21,weight='bold',color='#153853')
fig.text(.04,.88,'Canvi d’AUC a sis mesos respecte del model de 45 variables. Els valors negatius indiquen una pèrdua de discriminació.',fontsize=12)
fig.text(.04,.045,'PRO-ACT  /  Cinc particions per pacient  /  Intervals del 95 % amb 1.000 remostreigs aparellats  /  Camps de l’API',fontsize=11)
fig.savefig(ARREL/'figures/ablacions.png',dpi=180)
