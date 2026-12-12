"""Intervals aparellats de la diferència de pèrdua mensual respecte del model general."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

OUT = Path('exploracio_bulbar/resultats/experts_bulbars')
fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
colors = ['#006E65', '#276792', '#9B5032', '#675394']
noms = ['Recalibratge conjunt', 'Pes fix optimitzat', 'Correcció residual', 'Pes adaptatiu']
limits = []
for ax, target, titol in zip(axes, ['joint_nec','joint_proc'], ['Deteriorament funcional','Procediments inferits']):
    dades = pd.read_table(OUT/target/'comparacio.tsv')
    files = dades[(dades.grup == 'bulbar') & (dades.model != 'base')]
    ax.axvline(0, color='#293947', lw=1, ls='--')
    for y, (_, r) in enumerate(files.iterrows()):
        ax.plot([r.perdua_inf, r.perdua_sup], [y,y], color=colors[y], lw=2.5)
        ax.scatter(r.delta, y, color=colors[y], s=56, zorder=4)
        limits.extend([r.perdua_inf,r.perdua_sup])
    ax.set_title(f'{titol}  ·  {int(files.pacients.iloc[0])} persones', fontsize=11, loc='left')
    ax.set_yticks(range(4), noms)
    ax.set_ylim(3.55,-.55)
    ax.grid(axis='x', alpha=.14)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, labelsize=10)
for ax in axes:
    ax.set_xlim(min(limits)-.001,max(limits)+.001)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    ax.xaxis.set_major_formatter(lambda x,pos: f'{x:.3f}'.replace('.',','))
fig.subplots_adjust(left=.215,right=.97,top=.75,bottom=.22,wspace=.15)
fig.text(.035,.90,'Inici bulbar · Canvi de la pèrdua logarítmica per mes observat',size=16,weight='bold',color='#14394a')
fig.text(.035,.06,'Valors negatius afavoreixen la variant. Les línies mostren els intervals del 95 % de 1.000 remostreigs per pacient.',size=10)
fig.savefig(OUT/'comparacio.png',dpi=180)
