"""Corbes per escenari i horitzó en PNG i PDF."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import pandas as pd
from .calcula import ROOT

NOMS = {('joint_proc',1):'Gastrostomia inferida', ('joint_proc',2):'Ventilació inferida',
        ('joint_nec',1):'Deglució ≤ 2', ('joint_nec',2):'Capacitat vital < 50 %'}


def figura(d, vista, mes):
    fig, axes = plt.subplots(2,2,figsize=(12,8.5))
    for ax, ((target, k), titol) in zip(axes.flat,NOMS.items()):
        g = d[(d.objectiu==target)&(d.causa==k)].sort_values('llindar')
        x = g.llindar
        ax.plot(x,100*g.model,color='#00766c',lw=2.7,label='Segons el model',zorder=4)
        ax.plot(x,100*g.tots,color='#bd561e',lw=1.9,ls='--',label='Valorar tothom')
        ax.axhline(0,color='#34465a',lw=1.3,label='No valorar ningú')
        ic = g[g.model_inf.notna()]
        if len(ic):
            ax.vlines(ic.llindar,100*ic.model_inf,100*ic.model_sup,color='#00766c',lw=1.3)
            ax.scatter(ic.llindar,100*ic.model,s=18,color='#00766c',zorder=5)
        ax.set_xlim(5,50)
        ax.set_xticks([5,10,15,20,25,30,35,40,45,50])
        ax.set_ylim(bottom=min(-1.5,100*g.model.min()-.5,100*ic.model_inf.min()-.5))
        ax.set_title(titol,
                     loc='left',fontsize=14,color='#113955',weight='bold',pad=10)
        ax.text(1,1.05,f'{int(g.visites.iloc[0]):,} visites'.replace(',','.'),transform=ax.transAxes,
                ha='right',color='#476175',fontsize=10)
        ax.grid(axis='y',alpha=.2)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
    fig.subplots_adjust(left=.085,right=.96,top=.796,bottom=.18,hspace=.38,wspace=.18)
    fig.text(.05,.935,f'Benefici net de prioritzar una valoració a {mes} mesos',fontsize=21,weight='bold',color='#113955')
    escenari = 'Camps de l’API' if vista=='api' else 'Camps reduïts de la demostració'
    fig.text(.05,.89,escenari+'   /   Primer esdeveniment   /   Validació creuada per pacient a PRO-ACT',fontsize=12)
    fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.04,.88),ncol=3,frameon=False)
    fig.text(.02,.49,'Benefici net per 100 visites',rotation=90,ha='center',va='center',fontsize=12)
    fig.text(.52,.111,'Llindar de risc (%)',ha='center',fontsize=12)
    fig.text(.05,.058,'Com més alta és la corba, més benefici net estimat. La línia de valorar tothom continua per sota del límit inferior.',fontsize=10)
    nota = 'Barres verticals al 95 % amb 1.000 remostreigs per pacient.' if mes==6 else 'Estimacions puntuals.'
    fig.text(.05,.032,nota+' Escenaris exploratoris de priorització.',fontsize=10)
    return fig


if __name__ == '__main__':
    d = pd.read_table(ROOT/'resultats/corbes.tsv')
    with PdfPages(ROOT/'figures/corbes_decisio.pdf') as pdf:
        for mes in (6,3,12):
            for vista in ('api','demo'):
                fig = figura(d[(d.vista==vista)&(d.mes==mes)],vista,mes)
                pdf.savefig(fig)
                if mes==6:
                    fig.savefig(ROOT/f'figures/{vista}_6m.png',dpi=180)
                plt.close(fig)
