"""Exemples sintètics, gràfics i PDF de la interpretabilitat. Tots els pacients són ficticis.

    python -m experiments.exp7_exemples exemples   # examples/interpretabilitat/*.json i gràfics d'exemple
    python -m experiments.exp7_exemples cohort     # gràfics dels agregats de exp7_interpretabilitat
    python -m experiments.exp7_exemples pdf        # docs/interpretabilitat.pdf
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import interpretabilitat as I  # noqa: E402

EX = Path('examples/interpretabilitat')
OUT = Path('results/interpretabilitat')
PUJA, BAIXA, TOTAL, TINTA, SUAU = '#ec4647', '#257de0', '#8c8c8c', '#191919', '#666666'
# El color segueix el grup (ordre categòric fix), mai la posició.
COLOR_GRUP = dict(zip(I.GRUPS, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac',
                                '#008a17', '#6a4ce2', '#ec4647', '#8c8c8c']))
DESC = {'nutrition_first': 'nutrició primer', 'respiration_first': 'respiració primer',
        'death_first': 'mort primer', 'event_free': 'sense esdeveniment'}
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#bdbdbd', 'axes.labelcolor': SUAU, 'xtick.color': SUAU,
                     'ytick.color': SUAU, 'figure.dpi': 150, 'savefig.bbox': 'tight'})


def visites(dies, **series):
    out = []
    for i, d in enumerate(dies):
        v = {'day': d, 'tube': False, 'r3': 4}
        v.update({k: s[i] for k, s in series.items() if s[i] is not None})
        out.append(v)
    return out


DIES = [0, 91, 182, 273]
PACIENTS = {
    'bulbar_rapid': dict(
        descripcio='Inici bulbar amb empitjorament de parla, salivació i deglució i pèrdua de pes.',
        cas={'age_at_first': 66, 'sex': 'Female', 'bulbar_onset': True, 'onset_day': -300,
             'visits': visites(DIES, q1=[4, 3, 3, 2], q2=[4, 4, 3, 3], q3=[4, 4, 3, 3], r1=[4, 4, 4, 3],
                               r2=[4, 4, 4, 4], q4=[4, 4, 4, 4], q6=[4, 4, 3, 3], q7=[4, 4, 4, 4],
                               q8=[4, 4, 4, 3], q9=[3, 3, 3, 3], weight_kg=[68, 67, 65, 62.5],
                               fvc_pct=[92, 88, 84, 79], fvc_l=[2.9, 2.8, 2.65, 2.5])}),
    'respiratori': dict(
        descripcio='Inici espinal amb dispnea, ortopnea i caiguda de la capacitat vital.',
        cas={'age_at_first': 58, 'sex': 'Male', 'bulbar_onset': False, 'onset_day': -540,
             'visits': visites(DIES, q1=[4] * 4, q2=[4] * 4, q3=[4] * 4, r1=[4, 3, 3, 2], r2=[4, 4, 3, 3],
                               q4=[3, 3, 2, 2], q6=[3, 2, 2, 2], q7=[3, 3, 2, 2], q8=[3, 2, 2, 1],
                               q9=[2, 1, 1, 1], weight_kg=[80, 79.5, 79, 78], fvc_pct=[82, 72, 63, 55],
                               fvc_l=[3.6, 3.2, 2.8, 2.45], resp_rate=[16, 17, 18, 20])}),
    'espinal_lent': dict(
        descripcio='Progressió motora lenta, funció bulbar i respiratòria conservades.',
        cas={'age_at_first': 52, 'sex': 'Male', 'bulbar_onset': False, 'onset_day': -900,
             'visits': visites(DIES, q1=[4] * 4, q2=[4] * 4, q3=[4] * 4, r1=[4] * 4, r2=[4] * 4,
                               q4=[3, 3, 3, 3], q6=[3, 3, 3, 2], q7=[4, 4, 3, 3], q8=[3, 3, 2, 2],
                               q9=[2, 2, 2, 2], weight_kg=[77, 77, 76.5, 77], fvc_pct=[95, 94, 92, 91],
                               fvc_l=[4.1, 4.05, 4.0, 3.95])}),
    'perdua_pes': dict(
        descripcio='Pèrdua de pes progressiva amb la resta de valors gairebé estables.',
        cas={'age_at_first': 71, 'sex': 'Female', 'bulbar_onset': False, 'onset_day': -400,
             'visits': visites(DIES, q1=[4] * 4, q2=[4] * 4, q3=[4, 4, 4, 3], r1=[4] * 4, r2=[4] * 4,
                               q4=[3] * 4, q6=[3] * 4, q7=[3] * 4, q8=[3] * 4, q9=[2] * 4,
                               weight_kg=[70, 67, 63.5, 60], fvc_pct=[85, 83, 81, 80],
                               fvc_l=[2.5, 2.45, 2.4, 2.35])}),
    'dades_absents': dict(
        descripcio='Només els ítems obligatoris: sense pes ni capacitat vital (joint_nec no és avaluable).',
        cas={'age_at_first': 63, 'visits': visites(DIES[:3], q1=[4, 4, 3], q2=[4, 3, 3], q3=[4, 4, 3],
                                                    r1=[4, 4, 4], r2=[4, 4, 4])}),
}


def _pp(x):
    return f'{100 * x:+.1f}'.replace('.', ',')


def cascada(ax, bloc, h, o, titol, inici, final):
    grups = sorted([g for g in bloc['grups'] if abs(g['contribucio'][h][o]) >= .001],
                   key=lambda g: -abs(g['contribucio'][h][o]))
    noms = [inici] + [g['etiqueta'] for g in grups] + [final]
    base = bloc['linia_base'][h][o]
    vals = [g['contribucio'][h][o] for g in grups]
    y = np.arange(len(noms))[::-1]
    ax.barh(y[0], 100 * base, color=TOTAL, height=.6)
    ax.text(100 * base + .4, y[0], f'{100 * base:.1f}%'.replace('.', ','), va='center', color=TINTA)
    acc = base
    for i, v in enumerate(vals, 1):
        ax.barh(y[i], 100 * v, left=100 * acc, color=PUJA if v > 0 else BAIXA, height=.6)
        ax.text(100 * max(acc, acc + v) + .4, y[i], _pp(v) + ' pp', va='center', color=TINTA)
        acc += v
    ax.barh(y[-1], 100 * acc, color=TOTAL, height=.6)
    ax.text(100 * acc + .4, y[-1], f'{100 * acc:.1f}%'.replace('.', ','), va='center', color=TINTA)
    ax.set_yticks(y, noms)
    ax.set_xlabel('Probabilitat (%)')
    ax.set_title(titol, loc='left', color=TINTA, fontsize=10)
    ax.set_xlim(0, 100 * max(base, acc, *(base + np.cumsum(vals))) * 1.25 + 3)
    ax.grid(axis='x', color='#ececec')
    ax.set_axisbelow(True)


def heatmap_horitzons(r, target, path):
    bloc = r[target]['longitudinal']
    grups = [g for g in bloc['grups'] if any(abs(g['contribucio'][h][o]) > 1e-9
                                              for h in ('3', '6', '12') for o in I.DESENLLACOS)]
    fig, axs = plt.subplots(1, 3, figsize=(9, .45 * len(grups) + 1.4), sharey=True)
    lim = max(abs(g['contribucio'][h][o]) for g in grups for h in ('3', '6', '12') for o in I.DESENLLACOS[:3])
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('div', [BAIXA, '#efefef', PUJA])
    for ax, o in zip(axs, I.DESENLLACOS[:3]):
        M = np.array([[g['contribucio'][h][o] for h in ('3', '6', '12')] for g in grups])
        ax.imshow(100 * M, cmap=cmap, vmin=-100 * lim, vmax=100 * lim, aspect='auto')
        for (i, j), v in np.ndenumerate(M):
            ax.text(j, i, _pp(v), ha='center', va='center', fontsize=8, color=TINTA)
        ax.set_xticks(range(3), ['3 m', '6 m', '12 m'])
        ax.set_yticks(range(len(grups)), [g['etiqueta'] for g in grups])
        ax.set_title(DESC[o].capitalize(), color=TINTA, fontsize=10)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
    fig.suptitle('Contribució al canvi entre visites segons l’horitzó (punts percentuals)',
                 x=.02, ha='left', color=TINTA, fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def evolucio(nom, target, o, path):
    cas = PACIENTS[nom]['cas']
    passos, risc, dies = [], [], []
    for n in range(1, len(cas['visits']) + 1):
        r = I.explicar({**cas, 'visits': cas['visits'][:n]})[target]
        risc.append(r['actual']['12'][o])
        dies.append(cas['visits'][n - 1]['day'])
        if n > 1:
            passos.append({g['id']: g['contribucio']['12'][o] for g in r['longitudinal']['grups']})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.4), sharex=True, height_ratios=[1, 1.4])
    a1.plot(dies, 100 * np.array(risc), color=TINTA, lw=2, marker='o', ms=6)
    for d, p in zip(dies, risc):
        a1.annotate(f'{100 * p:.0f}%', (d, 100 * p), textcoords='offset points', xytext=(0, 8),
                    ha='center', color=TINTA)
    a1.set_ylabel(f'{DESC[o].capitalize()} a 12 m (%)')
    a1.set_ylim(0, min(108, 100 * max(risc) * 1.35))
    a1.set_yticks([t for t in range(0, 101, 25) if t <= 100 * max(risc) * 1.35])
    a1.grid(axis='y', color='#ececec')
    mid = [(a + b) / 2 for a, b in zip(dies[:-1], dies[1:])]
    presents = [g for g in I.GRUPS if any(abs(p.get(g, 0)) >= .003 for p in passos)]  # ≥ 0,3 pp
    pos, neg = np.zeros(len(passos)), np.zeros(len(passos))
    for g in presents:
        v = 100 * np.array([p.get(g, 0) for p in passos])
        base = np.where(v >= 0, pos, neg)
        a2.bar(mid, v, bottom=base, width=45, color=COLOR_GRUP[g], label=I.GRUPS[g][0],
               edgecolor='white', linewidth=1)
        pos, neg = pos + np.clip(v, 0, None), neg + np.clip(v, None, 0)
    for x, p in zip(mid, passos):
        a2.text(x, pos[mid.index(x)] + .5, _pp(sum(p.values())) + ' pp', ha='center', color=TINTA)
    a2.axhline(0, color='#bdbdbd', lw=1)
    a2.set_ylabel('Contribució al canvi (pp)')
    a2.set_xlabel('Dia de la visita')
    a2.set_xticks(dies)
    a2.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1.01, 1))
    a2.set_ylim(min(neg.min(), 0) * 1.3 - 1, pos.max() * 1.2 + 2)
    fig.suptitle(f'Evolució visita a visita · {target} · pacient fictici «{nom}»', x=.02, ha='left',
                 color=TINTA, fontsize=10)
    fig.savefig(path)
    plt.close(fig)


def exemples():
    EX.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    temps = []
    for nom, p in PACIENTS.items():
        r = I.explicar(p['cas'])
        temps.append(r['temps_ms'])
        r.pop('temps_ms')  # sortida determinista als fitxers d'exemple
        (EX / f'{nom}.json').write_text(json.dumps(
            {'descripcio': p['descripcio'] + ' Pacient fictici.', 'entrada': p['cas'], 'sortida': r},
            indent=1, ensure_ascii=False, allow_nan=False) + '\n')
        print(nom, {t: r[t]['status'] for t in ('joint_nec', 'joint_proc')}, flush=True)
    print('temps ms', temps)
    r = I.explicar(PACIENTS['bulbar_rapid']['cas'])
    t = 'joint_proc'
    fig, ax = plt.subplots(figsize=(7, 3.6))
    cascada(ax, r[t]['transversal'], '12', 'nutrition_first',
            'Gastrostomia primer a 12 mesos: per què difereix del perfil de referència',
            'Perfil de referència', 'Pacient (visita actual)')
    fig.savefig(OUT / 'fig_cascada_transversal.png')
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 3.2))
    cascada(ax, r[t]['longitudinal'], '12', 'nutrition_first',
            f"Gastrostomia primer a 12 mesos: canvi entre els dies {r['previous_day']} i {r['day']}",
            'Visita anterior', 'Visita actual')
    fig.savefig(OUT / 'fig_cascada_longitudinal.png')
    plt.close(fig)
    heatmap_horitzons(r, t, OUT / 'fig_horitzons.png')
    evolucio('respiratori', 'joint_nec', 'respiration_first', OUT / 'fig_evolucio.png')


def cohort():
    imp = pd.read_csv(OUT / 'importancia_global.csv')
    noms = {'bulbar': 'Deglució, parla i salivació', 'motor': 'Funció motora', 'resp': 'Símptomes respiratoris',
            'vc': 'Capacitat vital', 'pes': 'Pes', 'constants': 'Constants vitals', 'temps': 'Temps transcorregut',
            'perfil': 'Perfil i durada', 'mixtes': 'Mixtes'}
    for mode in ('transversal', 'longitudinal'):
        d = imp[(imp['mode'] == mode) & (imp.grup != 'mixtes')]
        grups = [g for g in noms if g in set(d.grup) and d[d.grup == g].mitjana_abs.max() > 0]
        fig, axs = plt.subplots(2, 2, figsize=(9, 5.6), sharex=True, sharey=True)
        vmax = 100 * d[d.desenllac.isin(['nutrition_first', 'respiration_first'])].mitjana_abs.max()
        for i, t in enumerate(['joint_nec', 'joint_proc']):
            for j, o in enumerate(['nutrition_first', 'respiration_first']):
                s = d[(d.target == t) & (d.desenllac == o)]
                M = np.array([[100 * s[(s.grup == g) & (s.mes == m)].mitjana_abs.iloc[0] for m in range(1, 13)]
                              for g in grups])
                ax = axs[i, j]
                im = ax.imshow(M, cmap='Blues', vmin=0, vmax=vmax, aspect='auto')
                ax.set_yticks(range(len(grups)), [noms[g] for g in grups])
                ax.set_xticks(range(0, 12, 2), range(1, 13, 2))
                ax.set_title(f'{t} · {DESC[o]}', color=TINTA, fontsize=9, loc='left')
                ax.spines[:].set_visible(False)
                ax.tick_params(length=0)
        for ax in axs[1]:
            ax.set_xlabel('Horitzó (mesos)')
        fig.colorbar(im, ax=axs, shrink=.7, label='Mitjana |contribució| (pp)')
        n = int(d.n.iloc[0])
        fig.suptitle(f'Importància {mode} per horitzó · {n} visites d’entrenament per objectiu (agregat)',
                     x=.02, ha='left', color=TINTA, fontsize=10)
        fig.savefig(OUT / f'fig_importancia_{mode}.png')
        plt.close(fig)
    c = pd.read_csv(OUT / 'comparacio_metodes.csv')
    etiqueta = {'owen': 'Owen exacte (proposat)', 'un_a_un': 'Un grup cada vegada',
                'perm_feat': 'Shapley per característiques', 'treeshap': 'TreeSHAP logits + cadena'}
    ordre = ['owen', 'treeshap', 'perm_feat', 'un_a_un']
    fig, axs = plt.subplots(1, 3, figsize=(10, 2.6), sharey=True)
    for ax, (col, tit) in zip(axs, [('error_additivitat_pp', 'Error d’additivitat (pp)'),
                                    ('mae_vs_owen_pp', 'Diferència amb Owen exacte (pp)'),
                                    ('ms_mediana', 'Temps per explicació (ms)')]):
        for k, t in enumerate(['joint_nec', 'joint_proc']):
            s = c[c.target == t].set_index('metode').loc[ordre]
            y = np.arange(len(ordre)) + (k - .5) * .36
            ax.barh(y, s[col], height=.34, color=['#257de0', '#f47230'][k], label=t)
            for yy, v in zip(y, s[col]):
                ax.text(v, yy, f' {v:.2f}'.replace('.', ','), va='center', fontsize=7, color=TINTA)
        ax.set_title(tit, color=TINTA, fontsize=9, loc='left')
        ax.set_yticks(range(len(ordre)), [etiqueta[m] for m in ordre])
        ax.invert_yaxis()
        ax.grid(axis='x', color='#ececec')
        ax.set_axisbelow(True)
    axs[0].legend(frameon=False, fontsize=8)
    fig.savefig(OUT / 'fig_comparacio_metodes.png')
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('ordre', choices=['exemples', 'cohort', 'pdf'])
    a = parser.parse_args()
    if a.ordre == 'pdf':
        from experiments.exp7_pdf import main
        main()
    else:
        {'exemples': exemples, 'cohort': cohort}[a.ordre]()
