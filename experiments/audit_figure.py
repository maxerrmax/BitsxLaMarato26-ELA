"""Figura per a la presentació a partir exclusivament dels CSV agregats."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path("results")
INK = "#14314B"
BLUE = "#126F80"
ORANGE = "#B54522"
GREY = "#617485"


def num(x):
    return f"{x:.3f}".replace(".",",")


def main():
    v = pd.read_csv(ROOT/"audit_veu/dsp.csv")
    strict = pd.read_csv(ROOT/"audit_veu/durada.csv")
    s = pd.read_csv(ROOT/"pont/metriques.csv").set_index("escenari")
    fig,axes = plt.subplots(1,2,figsize=(14,6.6))
    fig.subplots_adjust(left=.16,right=.965,top=.75,bottom=.24,wspace=.50)
    fig.text(.04,.91,"Què aporta la veu?",color=INK,weight="bold",size=24)
    fig.text(.04,.845,"VOC-ALS mesura l’estat actual. A PRO-ACT només podem simular què passaria si el poguéssim estimar.",
             size=13,color=GREY)
    for ax in axes:
        ax.tick_params(length=0,pad=8,colors=INK,labelsize=11)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
    ax=axes[0]
    ax.set_title("Deglució Q3 ≤ 3  ·  102 persones",loc="left",color=INK,weight="bold",pad=16)
    rows = pd.concat([v[v.prova.str.endswith("niuada Q3<=3")],strict[strict.prova.str.endswith("Q3<=3")]])
    assert len(rows)==3
    for y,(_,r) in zip([2,1,0],rows.iterrows()):
        ax.plot([r.ic025,r.ic975],[y,y],lw=3,color=BLUE,solid_capstyle="round")
        ax.scatter(r.valor,y,s=100,color=BLUE,zorder=3)
        ax.text(r.valor,y+.16,num(r.valor),ha="center",color=INK,weight="bold",size=12)
    ax.set_yticks([2,1,0],["60 variables","54 sense MPT\nni recompte","44 sense derivats\nde durada"])
    ax.set_xlim(.66,.93)
    ax.set_ylim(-.45,2.55)
    ax.set_xticks([.7,.75,.8,.85,.9],["0,70","0,75","0,80","0,85","0,90"])
    ax.grid(axis="x",color="#E1E9EB")
    ax.set_xlabel("AUC en validació niuada i IC del 95%",color=INK,labelpad=13,fontsize=11)
    ax=axes[1]
    ax.set_title("Simulació  ·  Gastrostomia a 6 mesos",loc="left",
                 color=INK,weight="bold",pad=16)
    p=s.loc[["bulbar3_mesurat","x1","x1.5","x2"],"auc"].to_numpy()
    base=s.at["sense_bulbar","auc"]
    ax.set_ylim(.795,.915)
    ax.set_xlim(-.4,3.55)
    ax.plot(range(4),p,color=GREY,lw=1.6)
    ax.scatter(range(4),p,s=100,color=[BLUE,BLUE,ORANGE,ORANGE],zorder=3)
    ax.axhline(base,color=GREY,lw=1.4,ls="--")
    ax.text(-.31,base-.006,"Sense estat bulbar  "+num(base),color=GREY,fontsize=10,va="top")
    for x,val in enumerate(p):
        ax.text(x,val+.007,num(val),color=INK,weight="bold",ha="center",size=12)
    ax.set_xticks(range(4),["Mesurat","×1","×1,5","×2"])
    ax.set_yticks([.80,.85,.90],["0,80","0,85","0,90"])
    ax.set_ylabel("AUC",color=INK)
    ax.set_xlabel("Error suposat respecte a l’error OOF de VOC-ALS",color=INK,labelpad=13,fontsize=11)
    fig.text(.04,.092,"IC per bootstrap de participants amb prediccions fixes. Simulació amb 20 rèpliques per escenari, dins de l’entrenament de PRO-ACT.",
             color=GREY,fontsize=10)
    fig.text(.04,.048,"Les cohorts no estan vinculades. No hi ha validació externa de la predicció de gastrostomia amb veu.",
             color=INK,fontsize=10,weight="bold")
    fig.savefig(ROOT/"pont/veu_i_simulacio.png",dpi=155,facecolor="white")


if __name__=="__main__":
    main()
