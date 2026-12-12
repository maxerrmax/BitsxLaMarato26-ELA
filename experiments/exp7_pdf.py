"""PDF breu de la interpretabilitat (docs/interpretabilitat.pdf) a partir dels resultats agregats.

python -m experiments.exp7_exemples pdf
"""
from pathlib import Path

import matplotlib
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

RES = Path('results/interpretabilitat')
DEST = Path('docs/interpretabilitat.pdf')
FONTS = Path(matplotlib.get_data_path()) / 'fonts/ttf'  # DejaVu: inclou ≤, ∈, ≠, Σ, Π
for nom, fitxer in [('R', 'DejaVuSans.ttf'), ('B', 'DejaVuSans-Bold.ttf'), ('I', 'DejaVuSans-Oblique.ttf')]:
    pdfmetrics.registerFont(TTFont(nom, str(FONTS / fitxer)))
TINTA, SUAU, ACCENT, PALID = '#191919', '#555555', '#1b64be', '#eef4fb'
S = {
    'h1': ParagraphStyle('h1', fontName='B', fontSize=18, leading=22, textColor=TINTA, spaceAfter=4),
    'sub': ParagraphStyle('sub', fontName='R', fontSize=10, leading=14, textColor=SUAU, spaceAfter=10),
    'h2': ParagraphStyle('h2', fontName='B', fontSize=12.5, leading=16, textColor=ACCENT, spaceBefore=8, spaceAfter=4),
    'p': ParagraphStyle('p', fontName='R', fontSize=9.3, leading=13.2, textColor=TINTA, alignment=TA_LEFT, spaceAfter=5),
    'eq': ParagraphStyle('eq', fontName='I', fontSize=9.3, leading=13.5, textColor=TINTA, leftIndent=14, spaceAfter=5,
                         backColor=PALID, borderPadding=(4, 6, 4, 6)),
    'cap': ParagraphStyle('cap', fontName='I', fontSize=8, leading=10.5, textColor=SUAU, spaceAfter=8),
    'cel': ParagraphStyle('cel', fontName='R', fontSize=7.8, leading=9.5, textColor=TINTA),
}


def P(text, estil='p'):
    return Paragraph(text, S[estil])


def figura(nom, amplada, peu):
    path = RES / nom
    img = Image(str(path))
    img.drawHeight = amplada * img.imageHeight / img.imageWidth
    img.drawWidth = amplada
    return [img, P(peu, 'cap')]


def taula(files, amplades, capcalera=True):
    t = Table([[Paragraph(str(c), S['cel']) for c in f] for f in files], colWidths=amplades)
    estil = [('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LINEBELOW', (0, 0), (-1, -1), .3, colors.HexColor('#d8d8d8')),
             ('TOPPADDING', (0, 0), (-1, -1), 2.5), ('BOTTOMPADDING', (0, 0), (-1, -1), 2.5)]
    if capcalera:
        estil += [('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(PALID))]
    t.setStyle(TableStyle(estil))
    return t


def _f(x, d=2):
    return f'{x:.{d}f}'.replace('.', ',')


def main():
    cmp = pd.read_csv(RES / 'comparacio_metodes.csv')
    est = pd.read_csv(RES / 'estabilitat_i_temps.csv')
    n = int(cmp.n.max())
    noms = {'owen': 'Owen exacte (proposat)', 'treeshap': 'TreeSHAP logits + regla de la cadena',
            'perm_feat': 'Shapley per característiques (permutacions)', 'un_a_un': 'Un grup cada vegada'}
    files = [['Mètode', 'Objectiu', 'Error additivitat (pp, mitjana / màx.)', 'Diferència amb Owen (pp)',
              'Mateix factor principal', 'Vectors incoherents', 'ms']]
    for m in ['owen', 'treeshap', 'perm_feat', 'un_a_un']:
        for _, r in cmp[cmp.metode == m].iterrows():
            files.append([noms[m], r.target, f'{_f(r.error_additivitat_pp, 3)} / {_f(r.error_additivitat_max_pp, 1)}',
                          _f(r.mae_vs_owen_pp, 3), f'{100 * r.mateix_principal:.0f}%',
                          '—' if pd.isna(r.incoherents) else f'{100 * r.incoherents:.0f}%', f'{r.ms_mediana:.0f}'])
    e = est.set_index(['target', 'mode'])
    def q(t, m, c):
        return e.loc[(t, m), c]
    w = A4[0] - 3.6 * cm
    doc = SimpleDocTemplate(str(DEST), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                            topMargin=1.6 * cm, bottomMargin=1.6 * cm,
                            title='Interpretabilitat individual i longitudinal · R1 ELA',
                            author='Equip R1 · bitsxLaMarató 2026')
    h = []
    h += [P('Per què ha canviat el risc?', 'h1'),
          P('Interpretabilitat individual i longitudinal dels models conjunts de riscos competitius · '
            'Repte 1 ELA · bitsxLaMarató 2026 · prototip de recerca', 'sub')]
    h += [P('1. Què s’explica', 'h2'),
          P('El model clínic (XGBoost en temps discret) dona, per a cada mes <i>j</i>, probabilitats condicionals '
            '<i>h<sub>j,k</sub>(x)</i> per a nutrició, respiració i mort. L’aplicació mostra les incidències '
            'acumulades del primer esdeveniment:'),
          P('F<sub>k,H</sub>(x) = Σ<sub>j≤H</sub> S<sub>j−1</sub>(x) · h<sub>j,k</sub>(x),   '
            'S<sub>j</sub>(x) = Π<sub>i≤j</sub> (1 − Σ<sub>c</sub> h<sub>i,c</sub>(x)),   H ∈ {3, 6, 12}', 'eq'),
          P('F és una funció no lineal (softmax mensual, producte de supervivències i suma) dels logits '
            'additius dels arbres. Els valors SHAP dels logits no es conserven per aquesta composició: la suma de '
            'contribucions no reprodueix ΔF i una variable pot pujar el logit d’una causa i alhora baixar-ne la '
            'CIF perquè una causa competidora buida abans el conjunt en risc. Per això expliquem directament '
            'F<sub>k,H</sub> per a cada causa i horitzó.')]
    h += [P('2. Mètode: valors d’Owen exactes sobre variables d’entrada', 'h2'),
          P('Els jugadors són les variables del contracte d’inferència (ítems ALSFRS-R, capacitat vital, pes, '
            'constants, perfil), mai les característiques derivades. Per a cada coalició S es construeix un '
            'historial híbrid i es recalcula tot el pipeline (sumes, pendents, ràtios). Així no hi ha doble '
            'comptatge ni vectors impossibles. El valor del joc és la CIF final del model congelat:'),
          P('v(S) = F<sub>k,H</sub>( pipeline( historial amb S del pacient i la resta de la línia de base ) )', 'eq'),
          P('<b>Transversal</b>: línia de base = perfil de referència (medianes de nivell i pendent de la cohort '
            'd’entrenament, sobre els mateixos dies de visita). <b>Longitudinal</b>: línia de base = visita '
            'anterior. Una variable fora de S repeteix a la visita nova el valor anterior. El jugador '
            '<i>temps</i> decideix si la visita nova va al seu dia o al de l’anterior. Els extrems coincideixen '
            'exactament amb les dues prediccions de l’aplicació. Els jugadors s’agrupen en dominis clínics '
            '(deglució; parla i salivació; funció motora; símptomes respiratoris; capacitat vital; pes; constants; '
            'perfil; temps). El valor d’Owen reparteix primer entre grups (Shapley del joc quocient) i després '
            'dins de cada grup. Es calcula de manera exacta enumerant les coalicions necessàries (≤ 6.400 per '
            'objectiu). Les variables sense canvi són jugadors nuls i es poden eliminar sense alterar la resta.')]
    h += [P('3. Garanties matemàtiques (comprovades als tests)', 'h2'),
          taula([['Propietat', 'Enunciat'],
                 ['Eficiència exacta', 'Σ<sub>i</sub> φ<sub>i</sub> = F(x) − F(base) per a cada causa i horitzó. '
                  'Error observat ≤ 3·10<sup>−16</sup>.'],
                 ['Fidelitat al model', 'v(tots) i v(cap) són les probabilitats de src.inference.predict. '
                  'Es comprova a cada crida (tolerància 10<sup>−9</sup>). Si falla, es llança un error.'],
                 ['Coherència entre causes', 'Les quatre categories sumen 1, i les contribucions de cada factor a les '
                  'quatre sumen 0.'],
                 ['Jugador nul, simetria, linealitat', 'Variables sense canvi: 0 exacte. Valors d’Owen únics amb '
                  'aquests axiomes i la propietat del quocient.'],
                 ['Estabilitat', '|φ′<sub>i</sub> − φ<sub>i</sub>| ≤ 2·max<sub>S</sub>|v′(S) − v(S)|: una '
                  'perturbació petita no mou les explicacions més del que mou el model.'],
                 ['Coherència entre visites', 'Els canvis consecutius es telescopen: la suma de contribucions de '
                  'totes les visites és la variació total.'],
                 ['Sense informació futura', 'Només s’usa l’historial rebut. La visita anterior es prediu amb '
                  'visits[:-1] i cap híbrid supera el dia actual.']],
                [3.6 * cm, w - 3.6 * cm])]
    h += [PageBreak(), P('4. Exemples (pacient fictici amb progressió bulbar)', 'h2')]
    h += figura('fig_cascada_transversal.png', w * .86,
                'Explicació individual: contribució de cada domini a la diferència entre el pacient i el perfil de '
                'referència (gastrostomia primer, 12 mesos). Vermell: augmenta. Blau: redueix.')
    h += figura('fig_cascada_longitudinal.png', w * .86,
                'Explicació longitudinal: descomposició exacta del canvi entre dues visites consecutives. El temps '
                'transcorregut és un factor propi: amb els mateixos valors, més temps implica pendents més lents.')
    h += figura('fig_horitzons.png', w * .9,
                'La importància canvia amb l’horitzó i amb la causa: la parla i la salivació pugen la nutrició '
                'primer i baixen la respiració primer (riscos competitius).')
    h += [PageBreak(), P('5. Evolució visita a visita', 'h2')]
    h += figura('fig_evolucio.png', w * .78,
                'Pacient fictici amb deteriorament respiratori. A cada visita, el canvi de risc a 12 mesos es '
                'reparteix exactament entre dominis.')
    h += [P(f'6. Comparació de metodologies ({n} parells de visites consecutives d’entrenament per objectiu)', 'h2'),
          P('Dades convertides al format de l’aplicació (sense analítiques). Només agregats. Mètriques sobre '
            'nutrició, respiració i mort a 3, 6 i 12 mesos. La diferència amb Owen és sobre grups comparables '
            '(els dominis bulbars s’ajunten perquè les característiques per a la comparació els barregen).'),
          taula(files, [4.4 * cm, 1.8 * cm, 2.9 * cm, 2.1 * cm, 2 * cm, 1.8 * cm, 1.1 * cm])]
    h += figura('fig_comparacio_metodes.png', w,
                'TreeSHAP sobre logits no és additiu en la CIF. Un grup cada vegada ignora les interaccions. '
                'Shapley per característiques és additiu però avalua vectors incoherents (p. ex. bulbar3 ≠ Q1+Q2+Q3) '
                'i depèn de la llavor.')
    h += [P('Estabilitat i cost', 'h2'),
          P(f"Amb una perturbació de pes +0,1 kg i capacitat vital +0,5 punts, el canvi màxim d’una contribució és de "
            f"{_f(q('joint_proc', 'canvi_contribucio_max_pp', '50%'))} pp (mediana) i "
            f"{_f(q('joint_proc', 'canvi_contribucio_max_pp', '95%'))} pp (P95) a joint_proc, i de "
            f"{_f(q('joint_nec', 'canvi_contribucio_max_pp', '50%'))} i {_f(q('joint_nec', 'canvi_contribucio_max_pp', '95%'))} pp "
            f"a joint_nec. Són del mateix ordre que el canvi de la predicció ({_f(q('joint_proc', 'canvi_prediccio_max_pp', '95%'))} i "
            f"{_f(q('joint_nec', 'canvi_prediccio_max_pp', '95%'))} pp, P95), com garanteix la cota. Els arbres són "
            f"constants a trossos: els salts apareixen quan es creua un llindar. Una explicació transversal per objectiu "
            f"triga {_f(q('joint_proc', 'transversal_ms', '50%'), 0)} ms de mediana. Una crida completa a explicar(), "
            f"amb dos objectius, transversal i longitudinal, triga 0,2–1,3 s en una CPU portàtil.")]
    h += figura('fig_importancia_transversal.png', w * .9,
                'Importància global derivada de les explicacions locals, per horitzó (1–12 mesos). Mitjana de '
                '|contribució| respecte al perfil de referència. Descriu el comportament del model, no la causalitat.')
    h += [P('7. Contribució predictiva no és causalitat', 'h2'),
          P('Una contribució diu quant ha mogut l’estimació del model el valor observat d’una variable respecte a '
            'la línia de base, amb la resta de variables com estan. No diu què passaria si es modifiqués la variable '
            'al pacient. Per exemple, el pes recull estat nutricional, progressió bulbar i decisions clíniques. '
            'Els textos de l’aplicació són plantilles deterministes amb «segons el model», sense verbs causals ni '
            'recomanacions. Un test ho comprova.'),
          P('8. Limitacions', 'h2'),
          P('• La referència transversal és un perfil sintètic de medianes de PRO-ACT (pacients d’assaig). Una altra '
            'referència canvia les contribucions, però no la predicció. • Els híbrids combinen variables del '
            'pacient i de la línia de base. Sempre passen pel pipeline real, però alguna combinació pot ser poc '
            'habitual (p. ex. deglució actual amb parla de referència). • A les visites, cada predicció mira '
            'els H mesos posteriors a la seva visita. Les finestres no coincideixen i el temps apareix com a factor. '
            '• Les dades absents tenen contribució pròpia: reflecteix com el model tracta l’absència. • L’agrupació és '
            'fixa a priori. Les variables correlacionades es reparteixen el crèdit. • No s’explica states_both_12m. '
            '• La cohort d’avaluació són visites d’entrenament convertides al format de l’aplicació, sense validació '
            'externa ni prospectiva.'),
          P('9. Integració', 'h2'),
          P('<font name="B">from src.interpretabilitat import explicar</font>. <font name="B">explicar(cas)</font> rep '
            'el mateix JSON que <font name="B">src.inference.predict</font> i retorna un JSON amb: predicció actual, '
            'anterior i canvi; contribucions per grup i variable (horitzons 3, 6 i 12; quatre desenllaços); '
            'principals factors a l’alça i a la baixa; textos en català; dades absents; limitacions i comprovacions '
            'de fidelitat. Exemples: examples/interpretabilitat/*.json. Documentació: docs/interpretabilitat.md. '
            'Tests: python -m unittest tests.test_interpretabilitat.')]
    doc.build(h)


if __name__ == '__main__':
    main()
