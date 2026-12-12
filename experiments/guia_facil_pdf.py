"""Guia fàcil del projecte (PDF) per explicar-lo a l'equip i al jurat. Només fa servir resultats agregats.

Ús: python -m experiments.guia_facil_pdf   →   docs/Guia_facil_ELA.pdf
Les xifres surten de results/xifres_presentacio.md (blocs A–K); les del bloc L i de la veu es llegeixen dels CSV
de results/exp11_marginal_r1r2/ i results/veu_llindars/ si existeixen.
"""
from pathlib import Path

import pandas as pd
from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (CondPageBreak, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

FONTS = Path("C:/Windows/Fonts")
pdfmetrics.registerFont(TTFont("A", str(FONTS / "arial.ttf")))
pdfmetrics.registerFont(TTFont("AB", str(FONTS / "arialbd.ttf")))
pdfmetrics.registerFont(TTFont("AI", str(FONTS / "ariali.ttf")))
pdfmetrics.registerFontFamily("A", normal="A", bold="AB", italic="AI", boldItalic="AB")

NAVY, TEAL, PALE, LIGHT, GRAY, ORANGE, BLUE, GREEN = (colors.HexColor(c) for c in
    ("#102840", "#00695F", "#E5F5EF", "#F0F5F8", "#476276", "#9C441E", "#3566b8", "#2f8f6b"))
OUT = Path("docs/Guia_facil_ELA.pdf")

S = dict(
    h1=ParagraphStyle("h1", fontName="AB", fontSize=19, leading=24, textColor=NAVY, spaceBefore=4, spaceAfter=8),
    h2=ParagraphStyle("h2", fontName="AB", fontSize=13, leading=17, textColor=TEAL, spaceBefore=10, spaceAfter=4),
    p=ParagraphStyle("p", fontName="A", fontSize=10.5, leading=15, textColor=NAVY, spaceAfter=6),
    small=ParagraphStyle("s", fontName="A", fontSize=8.5, leading=11.5, textColor=GRAY, spaceAfter=4),
    bullet=ParagraphStyle("b", fontName="A", fontSize=10.5, leading=15, textColor=NAVY, leftIndent=14,
                          bulletIndent=3, spaceAfter=3),
    box=ParagraphStyle("box", fontName="A", fontSize=10.5, leading=15, textColor=NAVY),
    cell=ParagraphStyle("c", fontName="A", fontSize=9, leading=12, textColor=NAVY),
    cellb=ParagraphStyle("cb", fontName="AB", fontSize=9, leading=12, textColor=colors.white),
    cover=ParagraphStyle("cv", fontName="AB", fontSize=30, leading=36, textColor=NAVY, alignment=TA_CENTER),
    coversub=ParagraphStyle("cvs", fontName="A", fontSize=14, leading=20, textColor=GRAY, alignment=TA_CENTER),
)


def P(t, s="p"):
    return Paragraph(t, S[s])


def B(items):
    return [Paragraph(t, S["bullet"], bulletText="•") for t in items]


def callout(title, text, color=PALE):
    t = Table([[Paragraph(f"<b>{title}</b><br/>{text}", S["box"])]], colWidths=[170 * mm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), color), ("BOX", (0, 0), (-1, -1), 0, color),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 8), ("BOTTOMPADDING", (0, 0), (-1, -1), 8)]))
    return KeepTogether([Spacer(1, 4), t, Spacer(1, 8)])


def table(head, rows, widths, bold_rows=()):
    data = [[Paragraph(h, S["cellb"]) for h in head]] + [[Paragraph(str(c), S["cell"]) for c in r] for r in rows]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#CFDEE4")),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    for i in range(1, len(data)):
        st.append(("BACKGROUND", (0, i), (-1, i), PALE if (i - 1) in bold_rows else (LIGHT if i % 2 else colors.white)))
    t.setStyle(TableStyle(st))
    return KeepTogether([t, Spacer(1, 8)])


def states_diagram():
    d = Drawing(170 * mm, 62 * mm)
    W = 170 * mm

    def node(x, y, w, h, label, sub, fill):
        d.add(Rect(x, y, w, h, rx=6, ry=6, fillColor=fill, strokeColor=None))
        d.add(String(x + w / 2, y + h / 2 + 2, label, fontName="AB", fontSize=10, fillColor=colors.white,
                     textAnchor="middle"))
        d.add(String(x + w / 2, y + h / 2 - 10, sub, fontName="A", fontSize=7.5, fillColor=colors.white,
                     textAnchor="middle"))

    def arrow(x1, y1, x2, y2, c=GRAY):
        d.add(Line(x1, y1, x2, y2, strokeColor=c, strokeWidth=1.4))
        import math
        a = math.atan2(y2 - y1, x2 - x1)
        p = [x2, y2, x2 - 7 * math.cos(a - .4), y2 - 7 * math.sin(a - .4), x2 - 7 * math.cos(a + .4),
             y2 - 7 * math.sin(a + .4)]
        d.add(Polygon(p, fillColor=c, strokeColor=c))

    bw, bh = 105, 38
    x0, y0 = 5, 78
    xm = W / 2 - bw / 2
    xr = W - bw - 5
    node(x0, y0, bw, bh, "1. Cap encara", "punt de partida", NAVY)
    node(xm, y0 + 55, bw, bh, "2. Nutrició primer", "gastrostomia / deglució", GREEN)
    node(xm, y0 - 55, bw, bh, "3. Respiració primer", "VNI / CV<50%", BLUE)
    node(xr, y0, bw, bh, "4. Tots dos", "el segon ja ha arribat", TEAL)
    node(xr, y0 - 55, bw, 30, "5. Mort", "", GRAY)
    arrow(x0 + bw, y0 + bh - 4, xm, y0 + 55 + bh / 2)
    arrow(x0 + bw, y0 + 4, xm, y0 - 55 + bh / 2)
    arrow(xm + bw, y0 + 55 + bh / 2, xr, y0 + bh - 4)
    arrow(xm + bw, y0 - 55 + bh / 2, xr, y0 + 4)
    arrow(xm + bw, y0 - 55 + 12, xr, y0 - 55 + 12, colors.HexColor("#A0AAB4"))
    d.add(String(W / 2, 3, "Cada mes el pacient es queda a la seva casella o salta per una fletxa. El model "
                 "aprèn la probabilitat de cada salt (des de qualsevol casella es pot morir).", fontName="AI", fontSize=8, fillColor=GRAY,
                 textAnchor="middle"))
    return d


def bars(rows, title):
    """rows: (etiqueta, valor 0-1, color). Barres horitzontals d'AUC entre 0,5 i 1."""
    h = 16 * len(rows) + 30
    d = Drawing(170 * mm, h)
    x0, wmax = 150, 170 * mm - 190
    d.add(String(0, h - 10, title, fontName="AB", fontSize=9, fillColor=NAVY))
    for i, (lab, v, c) in enumerate(rows):
        y = h - 32 - i * 16
        d.add(String(x0 - 6, y + 3, lab, fontName="A", fontSize=8.5, fillColor=NAVY, textAnchor="end"))
        d.add(Rect(x0, y, wmax, 11, fillColor=LIGHT, strokeColor=None))
        d.add(Rect(x0, y, wmax * (v - .5) / .5, 11, fillColor=c, strokeColor=None))
        d.add(String(x0 + wmax * (v - .5) / .5 + 4, y + 2.5, f"{v:.3f}".replace(".", ","), fontName="AB",
                     fontSize=8.5, fillColor=NAVY))
    d.add(String(x0, 2, "0,5 = moneda a l'aire", fontName="A", fontSize=7, fillColor=GRAY))
    d.add(String(x0 + wmax, 2, "1 = perfecte", fontName="A", fontSize=7, fillColor=GRAY, textAnchor="end"))
    return d


def f(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


def pc(x, d=0):
    return f"{100 * x:.{d}f}%".replace(".", ",")


def new_results():
    """Bloc L (qualsevol ordre i R1/R2) i llindars de veu, si ja s'han calculat."""
    out = {}
    m = Path("results/exp11_marginal_r1r2/marginal.csv")
    r = Path("results/exp11_marginal_r1r2/sense_r1r2.csv")
    v = Path("results/veu_llindars/llindars.csv")
    k = Path("results/veu_llindars/mdc.csv")
    if m.exists():
        out["marg"] = pd.read_csv(m)
    if r.exists():
        out["r12"] = pd.read_csv(r)
    if v.exists() and k.exists():
        out["thr"], out["mdc"] = pd.read_csv(v), pd.read_csv(k)
    return out


def build():
    N = new_results()
    st = []
    # ------------------------------------------------------------------ portada
    st += [Spacer(1, 55 * mm), P("Alè", "cover"), Spacer(1, 4 * mm),
           P("Anticipar si a una persona amb ELA li fallarà abans el menjar o el respirar", "coversub"),
           Spacer(1, 10 * mm),
           P("El projecte explicat fàcil, per entendre'l i saber-lo explicar", "coversub"),
           Spacer(1, 40 * mm),
           P("Repte 1 · bitsxLaMarató 2026 · Guia interna de l'equip · 12/12/2026<br/>"
             "Totes les xifres surten de <i>results/xifres_presentacio.md</i>. Prototip de recerca: no és un "
             "producte sanitari.", "small"),
           PageBreak()]

    # ------------------------------------------------------------------ 1
    st += [P("1. La pregunta, en un minut", "h1"),
           P("L'<b>ELA</b> és una malaltia que va afeblint els músculs. Tard o d'hora, la majoria de pacients "
             "tenen dos grans problemes:"),
           *B(["<b>Empassar</b>: menjar costa, la persona perd pes i hi ha risc que el menjar vagi als pulmons. La "
               "solució és la <b>gastrostomia</b>: un tub petit a l'estómac per alimentar-se.",
               "<b>Respirar</b>: els músculs de la respiració s'afebleixen. La solució és la <b>VNI</b> "
               "(ventilació no invasiva): una màscara que ajuda a respirar, sobretot de nit."]),
           P("<b>Per què importa l'ordre?</b> Posar la gastrostomia és més segur quan la respiració encara va bé. "
             "La guia europea (EAN 2024) diu que s'ha de parlar de la gastrostomia aviat i, si ja hi ha "
             "insuficiència respiratòria, primer cal la VNI. Si el metge sap <i>què arribarà abans</i>, pot "
             "planificar amb temps, en lloc d'anar a remolc."),
           callout("La nostra resposta",
                   "A cada visita, una <b>fitxa</b> que diu: quin és el risc de cada problema als 3, 6 i 12 mesos; "
                   "quin és més probable que arribi primer; quina probabilitat hi ha de tenir-los tots dos en un "
                   "any; i <b>per què</b> el model diu això. A més, el pacient pot gravar la veu des de casa i rebre "
                   "una alerta si la deglució sembla empitjorar."),
           P("2. D'on aprèn el model", "h1"),
           P("Fem servir <b>PRO-ACT</b>: una base de dades pública amb <b>9.751 pacients</b> d'assaigs clínics "
             "d'ELA, amb moltes visites cadascun. A cada visita hi ha:"),
           *B(["l'<b>ALSFRS-R</b>: un qüestionari de 12 preguntes (parlar, empassar, caminar, respirar…), cadascuna de "
               "0 (no pot) a 4 (normal);",
               "la <b>capacitat vital</b> (CV): quant aire pot treure d'un cop, en % del que tocaria;",
               "el pes, el pols, la freqüència respiratòria, l'edat i si la malaltia va començar per la boca/gola "
               "(<b>inici bulbar</b>) o per braços i cames."]),
           P("<b>Com evitem enganyar-nos.</b> Separem els pacients en dos grups abans de començar:"),
           *B(["<b>7.800 per aprendre</b>. Els dividim en 5 grups: entrenem amb 4 i comprovem amb el 5è, cinc "
               "vegades (<b>validació creuada</b>). Totes les decisions es prenen aquí.",
               "<b>1.951 guardats en una caixa tancada</b> (el <b>test</b>). L'hem obert <b>una sola vegada</b>, al "
               "final, amb el model ja decidit."]),
           callout("Analogia",
                   "És com preparar un examen amb exàmens d'altres anys (validació creuada) i després fer l'examen "
                   "de veritat amb preguntes que no has vist mai (test). Un mateix pacient mai no és a dos grups "
                   "alhora: si no, el model \"es copiaria\" d'ell mateix."),
           CondPageBreak(60 * mm)]

    # ------------------------------------------------------------------ 3
    st += [P("3. Què vol dir \"necessitar\" i \"fer\"", "h1"),
           P("A PRO-ACT no sempre consta el dia que es va posar la sonda o la màscara. Ho <b>deduïm</b> de les "
             "respostes del qüestionari. I fem dues versions de la pregunta:"),
           table(["", "Nutrició", "Respiració", "Per a què serveix"],
                 [["<b>Necessitat</b><br/>(la malaltia)", "Empassar ≤ 2: ja cal canviar la textura del menjar",
                   "Capacitat vital &lt; 50%", "Quan el cos ho començarà a necessitar"],
                  ["<b>Procediment</b><br/>(el que es fa)", "Gastrostomia: empassar ≤ 1 o ja fa servir sonda",
                   "VNI: la pregunta de respiració ≤ 3", "Quan es farà de debò"]],
                 [32, 45, 42, 51]),
           P("<b>Per què dues?</b> Perquè el que es fa depèn també de l'hospital. Al registre europeu PRECISION-ALS, "
             "els pacients amb VNI van del 8,5% al 49,6% segons el centre, amb la mateixa capacitat vital. La "
             "\"necessitat\" mesura la malaltia; el \"procediment\" mesura malaltia + decisions."),

           P("4. Com funciona el model", "h1"),
           P("Imagina un <b>joc de taulell amb cinc caselles</b>. Tothom comença a la casella 1. Cada mes, el pacient "
             "es queda on és o salta per una fletxa:"),
           states_diagram(),
           Spacer(1, 4),
           P("El model, a partir de les dades de la visita d'avui, calcula la probabilitat de cada salt "
             "<b>cada mes</b> durant 12 mesos. Encadenant els salts surten totes les xifres de la fitxa:"),
           *B(["<b>Nutrició primer / respiració primer</b>: la probabilitat d'arribar a la casella 2 o a la 3.",
               "<b>Tots dos</b>: arribar a la casella 4 en un any.",
               "<b>En qualsevol ordre</b>: necessitarà gastrostomia en un any, sigui abans o després de la VNI (casella 2 "
               "+ el camí 3 → 4). El mateix per a la VNI.",
               "<b>Ordre més probable</b>: si n'arriba alguna, quina és més probable que sigui la primera.",
               "<b>Si ja n'ha passat una</b> (per exemple, ja porta VNI), el joc de cinc caselles ja no serveix. "
               "Llavors fem servir un model <b>separat</b>, només per a la fita que falta (\"i la gastrostomia?\")."]),
           P("Com que tot surt del <b>mateix</b> model, les xifres sempre quadren entre elles (per exemple, "
             "\"tots dos\" mai pot ser més gran que \"algun\")."),
           P("I què hi ha dins? Un <b>XGBoost</b>", "h2"),
           P("Són centenars d'<b>arbres de decisió</b> petits, del tipus \"si empassar ≤ 3 i la capacitat vital baixa "
             "ràpid → més risc de respiració\". Cada arbre nou intenta corregir els errors dels anteriors, i la "
             "suma de tots dona la probabilitat. Fa servir <b>45 dades</b> de la visita: les preguntes del "
             "qüestionari, <b>com de ràpid</b> canvien (pendents), la capacitat vital, el pes, l'edat, l'inici "
             "bulbar… No necessita analítiques de sang (les vam treure i no es perd res)."),
           callout("Per què aquest model i no un altre?",
                   "N'hem provat una desena: regressió logística, Cox (l'estàndard dels estadístics), GAM, LightGBM, "
                   "CatBoost, xarxes neuronals (GRU-D), multitasca… i 36 configuracions de l'XGBoost. Tots queden "
                   "igual o per sota. Conclusió: el límit no és el model, és el soroll de les dades (les etiquetes "
                   "són deduïdes del qüestionari)."),
           CondPageBreak(60 * mm)]

    # ------------------------------------------------------------------ 5
    st += [P("5. Com llegir les xifres", "h1"),
           table(["Mesura", "Què vol dir, fàcil", "Com interpretar-la"],
                 [["<b>AUC</b>", "Agafa un pacient que SÍ ha tingut l'esdeveniment i un que NO. L'AUC és la "
                   "proporció de parelles on el model dona més risc al que sí.", "0,5 = tirar una moneda · "
                   "0,7 acceptable · 0,8 bo · 0,9 molt bo"],
                  ["<b>Calibratge (ECE)</b>", "Quan el model diu \"10%\", passa realment a 10 de cada 100? L'ECE és "
                   "l'error mitjà en punts.", "0,01 = s'equivoca 1 punt de mitjana (molt bo)"],
                  ["<b>IC 95%</b> [a–b]", "El rang on probablement és el valor real, tenint en compte l'atzar.",
                   "Si l'IC d'una diferència no inclou el 0, la diferència és real"],
                  ["<b>Predit / observat</b>", "Risc mitjà que diu el model contra el que va passar.",
                   "Com més semblants, millor"]],
                 [30, 85, 55]),
           P("6. Funciona? Els resultats", "h1"),
           P("<b>Les xifres principals són les del test</b>: 1.951 pacients que el model no havia vist mai, "
             "avaluats una sola vegada."),
           bars([("Gastrostomia primer, 6 m", .917, GREEN), ("VNI primer, 6 m", .858, BLUE),
                 ("Deglució ≤ 2 primer, 6 m", .863, GREEN), ("CV < 50% primer, 6 m", .911, BLUE),
                 ("Quin arriba abans (procediment)", .862, TEAL), ("Quin arriba abans (necessitat)", .865, TEAL),
                 ("Tots dos en 12 m (procediment)", .839, GRAY)],
                "AUC al test (pacients nous)"),
           Spacer(1, 6),
           *B(["<b>Ben calibrat</b>: al procediment, el model va predir de mitjana un 7,5% de gastrostomies a 6 mesos i "
               "n'hi va haver un 7,9%. ECE entre 0,010 i 0,018.",
               "<b>Coincideix amb la validació creuada</b> (diferències ≤ 0,015): el model no està \"enamorat\" "
               "de les dades d'entrenament.",
               "Per a \"quin arriba abans\" diem <b>≈0,86</b>, la xifra prudent (quan les dues coses passen gairebé "
               "alhora, no sabem quina va ser primer i les posem al punt mig)."]),
           P("Contra què ens hem comparat", "h2"),
           table(["Comparació", "Resultat", "Missatge"],
                 [["<b>Cox per causa</b> (el que faria un bioestadístic)", "L'app guanya en les 12 mètriques. VNI: "
                   "0,853 contra 0,798", "Millorem el mètode estàndard, i no per atzar"],
                  ["<b>Lizio 2026</b> (model publicat de gastrostomia)", "Discriminació igual (0,887 contra 0,879); "
                   "calibratge molt millor (ECE 0,010 contra 0,093)", "Ordenem igual de bé, però els nostres "
                   "percentatges són creïbles; el seu duplica el risc"],
                  ["<b>Població d'hospital</b> (més gent gran i més bulbars, com PRECISION-ALS)",
                   "0,901 i 0,858; predit 9,7% contra observat 9,9%", "Aguanta un canvi de població"],
                  ["<b>Sense espirometria</b>", "Procediment: VNI 0,815 (baixa 0,04)", "Funciona encara que "
                   "falti la CV"]],
                 [55, 60, 55]),
           CondPageBreak(60 * mm)]

    # ------------------------------------------------------------------ 7 novetats
    st += [P("7. Novetats d'avui", "h1")]
    if "marg" in N:
        m = N["marg"]
        rows = []
        for _, r in m[m.h == 12].iterrows():
            rows.append([f"{r.event} ({'procediment' if r.target == 'joint_proc' else 'necessitat'})",
                         f"{f(r.auc)} [{f(r.lo)}–{f(r.hi)}]", f"{pc(r.pred_mean, 1)} / {pc(r.obs_ipcw, 1)}",
                         f"{int(r.of_which_second)} de {int(r.cases)}", pc(r.pred_first_mean, 1)])
        st += [P("\"Necessitarà gastrostomia (o VNI) en un any, sigui la primera o la segona?\"", "h2"),
               P("Abans la fitxa només deia quina arribava <i>primer</i>. Però el metge també vol saber si "
                 "necessitarà la gastrostomia, encara que arribi després de la VNI. Ara la fitxa ho mostra "
                 "(\"en qualsevol ordre\"), calculat amb el mateix model de cinc estats. Validació creuada:"),
               table(["Esdeveniment en 12 mesos", "AUC [IC95%]", "Predit / observat", "Casos que van arribar "
                      "en segon lloc", "Si només miréssim \"primer\""], rows, [46, 34, 30, 32, 28]),
               callout("Per què importa",
                       "Si només mirem \"primer\", <b>infraestimem</b> qui necessitarà la gastrostomia (13,4% en lloc del "
                       "17,3% real) i sobretot la deglució ≤ 2 (18,9% en lloc del 28,5%): entre un 11% i un 25% dels "
                       "pacients hi arriben <b>després</b> de l'altre problema. La xifra nova està ben calibrada."),
               P("Observat corregit per la censura (IPCW): els pacients que deixen l'estudi abans de l'any no es "
                 "poden comptar directament.", "small")]
    else:
        st += [P("(Pendent: probabilitat \"en qualsevol ordre\".)")]
    if "r12" in N:
        r = N["r12"]
        get = lambda t, mod, col: float(r[(r.target == t) & (r.model == mod)][col].iloc[0])
        dl = lambda t, key: r[(r.target == t) & (r.model == "delta_" + key)].iloc[0]
        keys = [k[6:] for k in r[r.target == "joint_proc"].model if str(k).startswith("delta_")]
        st += [P("I si el model \"fa trampa\" amb la dispnea i l'ortopnea?", "h2"),
               P("Les preguntes R1 (falta d'aire) i R2 (no poder estar estirat) podrien estar influïdes per la VNI. "
                 "Hem tornat a entrenar el model <b>sense</b> aquestes preguntes:"),
               table(["Objectiu", "Respiració primer, 6 m: amb R1/R2", "Sense R1/R2"],
                     [[t2, f(get(t, "app_45", "auc_resp_6")), f(get(t, "sense_R1R2", "auc_resp_6"))]
                      for t, t2 in (("joint_proc", "Procediment (VNI)"), ("joint_nec", "Necessitat (CV<50%)"))],
                     [60, 55, 55]),
               P("<b>Resultat:</b> sense R1/R2 la VNI només perd 0,015 (i continua per sobre del Cox, 0,798), i la "
                 "capacitat vital &lt; 50% no canvia gens. Si el model fes trampa amb aquestes preguntes, cauria molt "
                 "més. La dispnea i l'ortopnea són símptomes reals que avisen que la respiració falla.")]
    else:
        st += [P("(Pendent: prova sense R1/R2.)")]
    st += [P("Un model per a tot, o un model per a cada fita?", "h2"),
           P("Abans teníem models <b>separats</b> (un per a la gastrostomia, un per a la VNI…) que semblaven una mica "
             "millors (0,892 i 0,850). Però els havíem avaluat amb visites diferents. Comparats de manera justa "
             "(mateixes visites, mateixa pregunta), <b>empaten</b> amb el de cinc estats (diferències ≤ 0,007). I si "
             "els posem junts a la pantalla, <b>es contradiuen</b> en un 10–31% de les visites. Per això:"),
           *B(["<b>Abans de la primera fita</b>: només el model de cinc estats (tot quadra).",
               "<b>Quan ja n'ha passat una</b>: el model separat de la que falta, que és l'únic que hi pot predir:"]),
           table(["Ja consta…", "Risc de…", "AUC a 6 mesos", "Predit / observat"],
                 [["VNI", "gastrostomia", "0,83", "21% / 26% (infraestima)"],
                  ["gastrostomia", "VNI", "0,75 (orientatiu)", "18% / 19%"],
                  ["capacitat vital &lt; 50%", "deglució ≤ 2", "0,78", "38% / 38%"],
                  ["deglució ≤ 2", "capacitat vital &lt; 50%", "0,87", "28% / 31%"]],
                 [45, 45, 40, 40]),
           P("La primera fila és clau: la guia EAN diu que, si hi ha insuficiència respiratòria, la gastrostomia es "
             "fa amb la VNI ja posada. Ara la fitxa també dona aquest risc.")]

    # ------------------------------------------------------------------ 8 explicabilitat
    st += [P("8. Per què el model diu això?", "h1"),
           P("A la fitxa hi ha dues explicacions, calculades amb <b>valors d'Owen</b> (un mètode de teoria de jocs "
             "per repartir un resultat entre els que hi han contribuït):"),
           *B(["<b>Per què aquest risc</b>: compara el pacient amb un pacient \"típic\" i reparteix la diferència "
               "entre grups de dades (empassar, respiració, capacitat vital, pes, perfil…).",
               "<b>Què ha canviat des de la visita anterior</b>: reparteix el canvi de risc entre el que ha canviat "
               "(per exemple, quants punts de risc s'expliquen perquè la deglució ha baixat un punt)."]),
           callout("Analogia",
                   "És com repartir el compte d'un sopar segons el que ha menjat cadascú: les parts sumen exactament "
                   "el total. I sempre ho diem així: són <b>associacions</b>, no causes. Que perdre pes vagi lligat a més risc no "
                   "vol dir que engreixar-se el baixi."),
           P("9. La veu", "h1"),
           P("El pacient grava 8 tasques curtes des de casa (vocals sostingudes i \"pa-ta-ka\"). Un model entrenat "
             "amb <b>VOC-ALS</b> (102 persones amb ELA) estima si la deglució <b>d'avui</b> ja és ≤ 2."),
           *B(["AUC 0,815 amb l'àudio original i 0,814 amb so de mòbil simulat (l'entrenem amb soroll a propòsit).",
               "<b>No prediu el futur</b>: diu com està ara. Serveix per <b>avisar entre visites</b>, no per "
               "diagnosticar.",
               "L'alerta és <b>personal</b>: les 2 primeres gravacions són de pràctica (al principi tothom millora "
               "una mica només per practicar), la 3a–5a fan de referència, i el límit és la referència + el "
               "<b>canvi mínim detectable</b>. Una gravació per sobre és un \"canvi\"; dues de seguides, una "
               "<b>alerta</b>. Les gravacions estranyes (una baixada gran o mala qualitat) no compten, i el metge "
               "les pot escoltar."])]
    if "thr" in N:
        t = N["thr"]
        a = t[t.llindar == "sens80_oof"].iloc[0]
        c = t[t.llindar == "actual_0.40"].iloc[0]
        md = N["mdc"]
        mm_ = md[(md.conjunt == "principal") & (md.grup == "tots")].iloc[0]
        st += [P("Els llindars, a partir de dades", "h2"),
               *B([f"Per detectar 8 de cada 10 persones amb deglució ≤ 2, el llindar hauria de ser "
                   f"<b>{f(a.valor, 2)}</b> (sensibilitat {pc(a.sens)}, especificitat {pc(a.spec)} "
                   f"[{pc(a.spec_lo)}–{pc(a.spec_hi)}]). L'antic, 0,40, només en detectava {pc(c.sens)}, tot i que "
                   f"gairebé no donava falses alarmes (especificitat {pc(c.spec)}).",
                   f"El soroll de gravació (sala, telèfon, soroll d'alta freqüència) mou la puntuació d'una mateixa "
                   f"persona uns {f(mm_['sem'], 2)} punts (SEM). El <b>canvi mínim detectable</b> és de "
                   f"<b>{f(mm_['mdc95'], 2)}</b>: canvis més petits poden ser soroll.",
                   "Amb la regla antiga (referència + 2 DE), només el soroll ja superava el límit en el 18% de les "
                   "gravacions; amb referència + MDC, en el 4%. <b>L'app ja fa servir referència + 0,32</b>, i 0,32 "
                   "també per marcar una baixada com a no comparable.",
                   "El 0,14 es mostra com a <b>zona de risc</b> (informatiu): per si algú ja comença amb la veu "
                   "afectada i, per tant, no canvia respecte a ell mateix.",
                   "Compte: són re-gravacions <b>simulades</b>, no la mateixa persona gravada en dies diferents. La "
                   "variabilitat real serà més gran: és un mínim."])]
    st += [CondPageBreak(60 * mm)]

    # ------------------------------------------------------------------ 10 limitacions
    st += [P("10. El que NO sabem (i ho diem)", "h1"),
           *B(["<b>Inici bulbar</b>: és el punt feble. Al test, per a deglució ≤ 2 l'AUC baixa a 0,667 (en global "
               "0,863). En aquests pacients el model ordena pitjor.",
               "<b>Dades d'assaigs clínics</b>: els pacients de PRO-ACT són més joves i amb menys inici bulbar que "
               "els d'un hospital. Ho hem simulat repesant, però <b>falta validació externa</b> amb dades reals "
               "d'un hospital (p. ex. Bellvitge).",
               "<b>Etiquetes deduïdes</b>: la gastrostomia i la VNI es dedueixen del qüestionari. Quan passen "
               "entre dues visites, no sabem el dia exacte.",
               "<b>El test ja s'havia mirat</b> abans amb uns models antics (no l'actual). Les xifres del test de "
               "l'app són d'una avaluació declarada i única.",
               "<b>La mort</b>: quan algú mor abans de l'esdeveniment, depèn molt de quant temps se'l segueix. "
               "Per això no ensenyem \"mort primer\" a les famílies.",
               "<b>La veu</b>: 102 persones i només 18 amb deglució ≤ 2; no tenim gravacions repetides; l'alerta no "
               "s'ha validat al llarg del temps.",
               "<b>Benefici clínic</b>: no hem demostrat que fer servir l'app millori la salut dels pacients. Caldria "
               "un estudi prospectiu."]),
           PageBreak(), P("11. Preguntes difícils del jurat", "h1"),
           table(["Pregunta", "Resposta curta"],
                 [["\"Una AUC de 0,9 no és massa bona per ser veritat?\"",
                   "Ho hem comprovat amb 1.951 pacients nous una sola vegada (0,917), contra Cox i contra un model "
                   "publicat. I diem on falla (bulbars, 0,667)."],
                  ["\"Això no ho fa ja un metge amb l'ALSFRS?\"",
                   "El metge veu l'estat d'avui. El model combina 45 dades i la velocitat de canvi i dona "
                   "probabilitats calibrades a 3, 6 i 12 mesos, i l'ordre. Contra Cox, guanyem +0,054 a la VNI."],
                  ["\"Per què no feu servir deep learning?\"",
                   "Ho vam provar (GRU-D, multitasca): no millora. L'XGBoost és més ràpid, més estable i "
                   "explicable."],
                  ["\"Funcionarà al nostre hospital?\"",
                   "Ho hem simulat amb una població com PRECISION-ALS i aguanta. Però cal recalibrar-lo amb dades "
                   "locals: els criteris de VNI i gastrostomia canvien d'un centre a l'altre."],
                  ["\"I si falta l'espirometria?\"",
                   "Funciona igualment per al procediment (VNI 0,815). Per a CV < 50% no fa la predicció si no hi "
                   "ha cap CV."],
                  ["\"La veu diagnostica la disfàgia?\"",
                   "No. És un triatge entre visites: avisa el metge, que escolta l'àudio i decideix."],
                  ["\"Les explicacions són causals?\"",
                   "No: són associacions. Ho diu la mateixa fitxa."],
                  ["\"Els pacients de la veu i els de PRO-ACT són els mateixos?\"",
                   "No, i no es poden enllaçar. Són dos models independents: el clínic prediu el futur i el de veu "
                   "estima la deglució d'avui. No diem que la veu millori la predicció; caldria un estudi amb tots "
                   "dos alhora."],
                  ["\"Tots els pacients tenen les visites igual d'espaiades?\"",
                   "No: entre visites, mediana de 31 dies (del 10% al 90%: de 21 a 68). El model prediu des de cada "
                   "visita i fa servir les dates reals (pendents per mes, dies des de l'última espirometria)."],
                  ["\"Per què un sol model i no un per fita?\"",
                   "Comparats de manera justa, empaten, però els separats es contradiuen entre ells. Els fem servir "
                   "només quan ja ha passat una fita."]],
                 [60, 110]),
           PageBreak(),
           P("12. Glossari", "h1"),
           table(["Paraula", "Què és"],
                 [["ALSFRS-R", "Qüestionari de 12 preguntes de l'ELA, de 0 a 4 cadascuna (48 = normal)."],
                  ["Inici bulbar", "Quan l'ELA comença pels músculs de la boca i la gola (parlar, empassar)."],
                  ["Gastrostomia (PEG)", "Tub a l'estómac per alimentar-se."],
                  ["VNI", "Ventilació no invasiva: màscara que ajuda a respirar."],
                  ["Capacitat vital (CV, FVC)", "Aire màxim que es pot treure; en % del valor esperat."],
                  ["Riscos competitius", "Quan un esdeveniment (p. ex. la mort) impedeix veure'n un altre."],
                  ["Model multiestat", "Model que segueix el pacient per diverses caselles (estats) al llarg del "
                   "temps."],
                  ["Validació creuada", "Entrenar amb una part i comprovar amb una altra, rotant."],
                  ["Test", "Pacients reservats que el model no veu fins al final."],
                  ["AUC", "Capacitat d'ordenar: més risc a qui sí que a qui no (0,5 atzar, 1 perfecte)."],
                  ["Calibratge / ECE", "Si els percentatges predits coincideixen amb la realitat."],
                  ["Censura", "Pacients que surten de l'estudi abans de saber què els passa."],
                  ["IPCW", "Correcció que dona més pes als pacients semblants als que van sortir de l'estudi."],
                  ["Valors d'Owen / Shapley", "Repartiment just d'un resultat entre les dades que hi contribueixen."],
                  ["SEM / MDC", "Error de mesura i canvi mínim que es pot distingir del soroll."],
                  ["PRO-ACT, VOC-ALS", "Bases de dades públiques: assaigs clínics d'ELA i gravacions de veu."]],
                 [45, 125])]
    return st


def on_page(c, doc):
    c.saveState()
    c.setFillColor(TEAL)
    c.rect(0, A4[1] - 5, A4[0], 5, fill=1, stroke=0)
    if doc.page > 1:
        c.setFont("A", 8)
        c.setFillColor(GRAY)
        c.drawString(20 * mm, 10 * mm, "Alè · Repte 1 bitsxLaMarató 2026 · guia fàcil de l'equip")
        c.drawRightString(A4[0] - 20 * mm, 10 * mm, str(doc.page))
    c.restoreState()


def main():
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm,
                            bottomMargin=18 * mm, title="Alè · el projecte explicat fàcil",
                            author="Equip R1 · bitsxLaMarató 2026")
    doc.build(build(), onFirstPage=on_page, onLaterPages=on_page)
    print(OUT)


if __name__ == "__main__":
    main()
