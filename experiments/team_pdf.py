"""Genera la guia de l’equip amb resultats agregats i un cas fictici."""
from pathlib import Path
import json
import pandas as pd
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

for name,style in [('R','Regular'),('B','Bold')]:
    pdfmetrics.registerFont(TTFont(name,f'/usr/share/fonts/noto/NotoSans-{style}.ttf'))
W,H=595,842
navy='#102840'; teal='#00695F'; aqua='#80E6CA'; ink='#203A4F'; gray='#476276'
pale='#E5F5EF'; light='#F0F5F8'; rule='#CFDEE4'; orange='#9C441E'; white='#FFFFFF'
c=canvas.Canvas('docs/Guia_equip_ELA.pdf',pagesize=(W,H))
c.setTitle('ELA · Guia de l’equip | Repte 1 · bitsxLaMarató 2026')
c.setAuthor('Equip R1 · bitsxLaMarató')
def box(x,y,w,h,fill,r=0):
    c.setFillColor(HexColor(fill))
    c.roundRect(x,H-y-h,w,h,r,fill=1,stroke=0)
def txt(x,y,s,size=11,font='R',color=ink,right=False):
    width=pdfmetrics.stringWidth(s,font,size)
    assert (x-width>=0 if right else x+width<W),s
    c.setFont(font,size); c.setFillColor(HexColor(color))
    (c.drawRightString if right else c.drawString)(x,H-y,s)
def para(x,y,s,w=507,size=11,step=17,color=ink,font='R'):
    line=''
    for word in s.split():
        trial=(line+' '+word).strip()
        if pdfmetrics.stringWidth(trial,font,size)>w:
            txt(x,y,line,size,font,color); y+=step; line=word
        else: line=trial
    txt(x,y,line,size,font,color)
    return y+step
def page(n,section,title,sub):
    box(0,0,W,7,teal)
    txt(44,40,'R1    /    bitsxLaMarató 2026',10,'B',teal)
    txt(551,40,section.upper(),9,'B',gray,True)
    txt(44,92,title,24,'B',navy)
    para(44,121,sub,505,12,18,gray)
    box(44,791,507,1,rule)
    txt(44,812,'PROTOTIP DE RECERCA     /     ÚS INTERN DE L’EQUIP',8,'B',gray)
    txt(551,812,f'{n:02d}   /   08',9,'B',teal,True)
def title(y,s):
    txt(44,y,s,15,'B',navy)
def call(y,label,s,h=95):
    box(44,y,507,h,pale,9)
    txt(59,y+23,label,11,'B',teal)
    bottom=para(59,y+44,s,472,10.5,15)
    assert bottom<=y+h+8,(label,bottom)
def item(y,label,s):
    txt(44,y,label,12,'B',teal)
    para(44,y+19,s,503,10.7,16)
def table(y,heads,rows,points,bold=(),h=33):
    box(44,y,507,h,navy,5)
    for i,head in enumerate(heads):
        txt(points[i],y+h*.64,head,9,'B',white,i>0)
    for j,row in enumerate(rows):
        yy=y+(j+1)*h
        box(44,yy,507,h,pale if j in bold else [light,white][j%2])
        for i,col in enumerate(row):
            txt(points[i],yy+h*.65,str(col),10,'B' if j in bold else 'R',teal if j in bold else ink,i>0)
def fmt(x,d=3):
    return f'{x:.{d}f}'.replace('.',',')
def done():
    c.showPage()

# 1
box(0,0,W,355,navy)
txt(44,47,'bitsxLaMarató    /    Repte 1    /    IDIBELL',11,'B',aqua)
txt(44,115,'Menjar i respirar',36,'B',white)
txt(44,160,'amb ELA',36,'B',white)
para(45,211,'Què es deteriorarà primer i com canvia el risc a cada visita?',480,18,26,white)
txt(45,318,'GUIA DE L’EQUIP     /     12 DES 2026     /     PROTOTIP DE RECERCA',9,'B',aqua)
title(405,'El projecte en trenta segons')
para(44,437,'Amb l’historial disponible avui estimem què pot passar en els pròxims 3, 6 i 12 mesos. Distingim els canvis funcionals dels procediments que consten als registres. La veu aporta informació addicional sobre la deglució actual.',502,12,19)
for j,(v,l,s) in enumerate([('0,870','Ordre del deteriorament','AUC a 12 mesos'),('0,881','Ordre dels procediments','AUC a 12 mesos'),('0,808','Veu original','AUC de Q3 ≤ 2 avui')]):
    x=44+j*172
    box(x,533,163,105,light,9)
    txt(x+12,570,v,22,'B',teal)
    txt(x+12,594,l,10,'B',navy)
    txt(x+12,617,s,9,'R',gray)
call(666,'Com llegir les xifres','L’AUC mesura la capacitat d’ordenar els casos segons el risc. Una AUC de 0,87 no significa un 87 % d’encerts ni un 87 % de risc per a un pacient. Avaluem la veu i el pronòstic en cohorts diferents.',100)
txt(551,812,'01   /   08',9,'B',teal,True)
done()
# 2
page(2,'Dades i etiquetes','Dues preguntes per a cada visita','La deglució i la respiració poden canviar abans que es registri un procediment. Per això entrenem dos models conjunts.')
title(185,'01    Quin indicador funcional apareixerà primer?')
para(44,210,'Q3 és l’ítem de deglució de l’escala funcional ALSFRS-R. Va de 4 a 0 i una xifra més baixa indica més dificultat. Comparem Q3 ≤ 2 amb una capacitat vital forçada (FVC) o lenta (SVC) inferior al 50 % del valor predit. Són indicadors, no indicacions d’intervenció.')
title(303,'02    Quin procediment es registrarà primer?')
para(44,329,'Inferim l’ús de sonda a partir de Q5b, Q3 ≤ 1 i, quan en disposem, les dates d’esdeveniments adversos. El suport ventilatori s’infereix de l’escala respiratòria. Les decisions, les preferències i l’accés també hi influeixen.')
title(420,'De 9.751 persones a les mostres d’avaluació')
table(443,['PRO-ACT · validació interna','Persones','Visites','Ordre avaluable'],[
['Indicadors funcionals','4.108','11.355','3.028 visites'],
['Procediments inferits','6.875','24.856','5.224 visites']],[55,330,410,540])
para(44,574,'Les dues mostres provenen de les 7.800 persones d’entrenament i se solapen. Només avaluem l’ordre a 12 mesos quan s’observa un dels dos esdeveniments en aquest termini. Les visites repetides no són persones noves.',505,10.7,16,gray)
call(655,'Quin paper hi té el pes?','El pes i la seva evolució són predictors. Hem estudiat la pèrdua del 5 % per separat. El desenllaç nutricional del model conjunt de deteriorament és Q3 ≤ 2.',93)
done()
# 3
page(3,'Exemple d’ús','Una visita canvia el pronòstic','Cas fictici del paquet. Persona de 61 anys a l’inici. En 75 dies, Q3 passa de 4 a 3, el pes de 66 a 64 kg i la FVC del 86 % al 74 %.')
title(183,'Després de la segona visita')
example=json.loads(Path('examples/prediction.json').read_text())
colors=[teal,'#4567A0','#BD6339','#DAE4EB']
keys=['nutrition_first','respiration_first','death_first','event_free']
for i,l in enumerate(['Deglució primer','Respiració primer','Mort abans','Cap esdeveniment']):
    x=[44,189,340,455][i]
    box(x,207,9,9,colors[i],2); txt(x+13,216,l,9,'R')
for j,h in enumerate(['3','6','12']):
    y=241+55*j
    txt(44,y+18,h+' mesos',10,'B')
    x=111
    for i,k in enumerate(keys):
        p=example['joint_nec']['clinical'][h][k]
        w=440*p
        box(x,y,w,28,colors[i])
        if w>33:txt(x+w/2-14,y+18,fmt(100*p,1)+'%',9,'B',white if i!=3 else navy)
        x+=w
para(44,425,'A la primera visita, el risc a sis mesos era del 2,0 % per a la deglució primer i del 7,0 % per a la respiració primer. Després de la segona, l’ordre s’inverteix. Les xifres són 35,1 % i 25,9 %, amb un 2,2 % de mort abans de tots dos i un 36,8 % sense cap dels tres esdeveniments.',507,11,17)
title(527,'I la gastrostomia?')
para(44,553,'En el mateix exemple, el model de procediments estima un 18,8 % de probabilitat que es registri primer la sonda en sis mesos. És una pregunta diferent de si empitjorarà la deglució.')
call(644,'Regla per a la demostració','Feu servir només les visites disponibles en la data triada. Si el primer esdeveniment ja ha passat, s’indica com a observat. Si manca el percentatge respiratori necessari, s’indica que falten dades. Cap dels dos casos significa risc zero.',110)
done()
# 4
page(4,'Experiments','Quin model hem triat?','Comparem els models en les mateixes persones. La taula mostra l’AUC de l’ordre dels dos esdeveniments en un any. Com més alta és l’AUC, millor distingeix el model què passarà primer.')
scores=pd.read_csv('results/experiments/exp6/summary.tsv',sep='\t')
names={'clinical':'XGBoost clínic','states':'Multiestat','grud':'GRU-D amb atenció','multitask':'Xarxa multitasca'}
rows=[[label]+[fmt(v,4) for v in scores.loc[scores.model==key,'order_auc']] for key,label in names.items()]
table(186,['Model','Deterioraments','Procediments'],rows,[55,365,539],(0,))
item(393,'XGBoost clínic   /   Pronòstic principal','Aprèn riscos mensuals a partir de les mesures i els canvis previs. La mort competeix amb els dos esdeveniments. En retirar les variables del protocol, el rendiment gairebé no va canviar.')
item(483,'Multiestat   /   Probabilitat que es produeixin tots dos','Modela les transicions després del primer esdeveniment. L’avantatge en l’ordre és petit i incert. Per als dos deterioraments en un any, l’AUC és 0,845. No fem servir l’estimació de l’interval entre esdeveniments perquè no va superar la mediana d’entrenament.')
item(590,'GRU-D i multitasca   /   Recerca','Les dues xarxes van quedar per sota en l’ordre. Per a la capacitat vital a sis mesos, la multitasca va reduir l’error mitjà de 14,2 a 10,4 punts percentuals respecte a repetir l’última mesura. No va millorar la predicció del pes ni de Q3.')
call(682,'Què executa l’aplicació?','XGBoost per al primer esdeveniment i el model multiestat per a tots dos. Les xarxes neuronals són experiments i no calen per executar la demostració.',86)
done()
# 5
page(5,'VOC-ALS','Què aprenem de la veu?','La pregunta és si una persona amb ELA presenta avui dificultats de deglució segons l’ítem Q3. No disposem de seguiment de gastrostomia vinculat als àudios.')
for i,(v,l) in enumerate([('1.224','fitxers WAV'),('153','participants'),('102','amb ELA'),('18','amb Q3 ≤ 2')]):
    x=44+i*128
    box(x,175,122,82,light,8)
    txt(x+11,208,v,21,'B',teal)
    txt(x+11,236,l,9,'B',gray)
item(302,'1    Vuit enregistraments per persona','Cinc vocals sostingudes (A, E, I, O, U) i tres repeticions rítmiques (PA, TA, KA). Els 51 controls queden fora de l’avaluació de la deglució. Per a aquest objectiu fem servir 816 fitxers de les 102 persones amb ELA.')
item(397,'2    De l’ona a 59 variables acústiques','Convertim a mono i remostregem a 16 kHz. Normalitzem el pic i retallem el silenci dels extrems. Conservem les pauses internes. Mesurem freqüència, ritme, energia, durada i forma de l’espectre.')
item(492,'3    Una puntuació per persona','Una regressió logística regularitzada aprèn a separar Q3 ≤ 2 de Q3 > 2. Q3 és l’etiqueta, no una entrada de veu. La imputació, l’escalat i l’ajust de la regularització es fan en l’entrenament. Totes les tasques d’una persona es mantenen juntes.')
item(586,'4    Què significa el resultat?','Una puntuació alta suggereix més semblança amb el grup Q3 ≤ 2. No és una probabilitat individual validada ni una indicació per col·locar una sonda.')
call(662,'Per què apareixen AUC diferents?','La comparació històrica de 0,816 incloïa una variable amb l’edat. El model auditat V0 va obtenir 0,808 només amb àudio i validació niada. En 100 permutacions amb reajust, cap no va igualar el resultat real (p = 0,0099). Això no descarta tots els biaixos.',108)
done()
# 6
page(6,'Robustesa de l’àudio','Què passa quan hi ha soroll?','Apliquem les mateixes condicions a cada persona en totes les variants. Només afegim còpies amb soroll a l’entrenament. Una mateixa persona mai no apareix als dos costats d’una partició.')
audio=pd.read_csv('results/audio_stress/comparison.tsv',sep='\t')
auc=audio.pivot(index='mode',columns='scene',values='auc')
labels={'V0':'Original','V1':'Filtre de 60 Hz sense component continu','V2':'Reducció espectral del soroll','V3':'Activitat amb llindar adaptable','V4':'Banda de 8 kHz','V5':'Entrenament amb soroll','V6':'Filtre, banda i augment de dades'}
table(175,['Variant · AUC','Original','Sala','Banda alta'],[[k+'   '+l]+[fmt(auc.loc[k,s]) for s in ['clean','room','band']] for k,l in labels.items()],[54,366,443,539],(5,),31)
para(44,449,'Sala afegeix soroll de fons greu a 10 dB i una reflexió als 60 ms. Banda alta afegeix soroll per sobre de 4,2 kHz a 20 dB. Són alteracions sintètiques dels mateixos fitxers.',507,10,15,gray)
title(520,'Prova addicional amb un canal simulat de 48 kHz')
for i,(k,s,label) in enumerate([('V0','phone','Original'),('V5','phone','Amb augment'),('V5','phone_matched','Augment + banda')]):
    y=545+i*33
    txt(44,y+12,label,10,'B')
    box(177,y,303,15,light,4)
    box(177,y,303*auc.loc[k,s],15,[gray,teal,teal][i],4)
    txt(540,y+12,fmt(auc.loc[k,s]),11,'B',navy,True)
call(663,'Què canvia per a la demostració?','El mode robust fa servir V5 i ajusta la banda dels enregistraments de més de 8 kHz. Als originals, el canvi d’AUC va ser +0,007 (interval del 95 % de −0,012 a +0,025). No hi ha millora concloent en net. Falta validar-ho amb mòbils reals.',103)
done()
# 7
page(7,'Defensa científica','Sis respostes per al jurat','Les sis preguntes de la presentació de biaixos, aplicades al prototip que podem ensenyar.')
questions=[
('01    Quin és el temps zero?','Cada visita elegible. Només hi entra informació disponible fins aquell dia. Avaluem punts de predicció separats almenys 60 dies durant els primers 24 mesos.'),
('02    Qui falta a les dades?','PRO-ACT agrupa assaigs. Hi falten pacients sense seguiment suficient i casos amb l’esdeveniment ja present. L’AUC de sonda primer a sis mesos baixa de 0,896 a 0,819 quan l’inici és bulbar.'),
('03    Com tractem la censura i la mort?','Aproximem l’esdeveniment pel punt mitjà entre visites. Si els intervals se solapen, censurem l’ordre incert. La mort és un esdeveniment competitiu. Hi pot haver intervencions no observades entre l’última visita i la mort.'),
('04    Necessitat o decisió?','Distingim els llindars mesurats dels procediments inferits. Col·locar una sonda també depèn de decisions, preferències i accés. Cap resultat prescriu quan s’ha d’intervenir.'),
('05    Pot veure el futur, el model?','Les cinc particions separen persones. Hem exclòs camps de l’assaig. Sense Q3 ni variables derivades, l’AUC de sonda primer a sis mesos va passar de 0,906 a 0,898. La validació no garanteix l’absència de tots els biaixos.'),
('06    Està ben calibrat i funciona fora de PRO-ACT?','L’error mitjà de calibratge agrupat a sis mesos va ser d’1,6 i 1,7 punts percentuals per als dos deterioraments. L’hem estimat amb Aalen–Johansen. Falta validació externa i prospectiva.')]
for i,(q,a) in enumerate(questions):
    item(178+i*99,q,a)
done()
# 8
page(8,'Guió de demostració','Com explicar-ho en dos minuts','Comenceu amb el cas fictici. Mostreu les prediccions de consulta i veu en vistes separades. Acabeu amb el que caldria per connectar-les.')
item(177,'0:00–0:25    Presenteu la pregunta','Què passarà primer, la dificultat de deglució o el deteriorament respiratori? Mostreu què sabíem a la primera visita. Trieu l’horitzó de sis mesos.')
item(264,'0:25–0:55    Passeu a la segona visita','Mostreu el canvi de pes, deglució i capacitat vital. Expliqueu per què canvia el pronòstic. Compareu el risc d’empitjorar amb el de rebre una sonda.')
item(354,'0:55–1:25    Ensenyeu les vuit tasques de veu','Mostreu un senyal i el control tècnic. Si hi ha saturació o volum insuficient, reviseu la presa. L’algorisme no certifica que s’hagi pronunciat la síl·laba correcta. Eviteu avaluar clínicament una persona del públic.')
item(456,'1:25–2:00    Expliqueu què falta','La veu no actualitza automàticament el pronòstic. El 85–88 % històric és recuperació d’una diferència d’AUC en una simulació amb valors clínics pertorbats. Per comprovar-ho caldrien àudios i visites de les mateixes persones al llarg del temps.')
title(574,'Mapa de fitxers de l’equip')
for i,(l,r) in enumerate([('Connectar l’aplicació','docs/inferencia.md'),('Cas i resultat d’exemple','examples/visit.json  ·  examples/prediction.json'),('Validació clínica','results/experiments/exp6/summary.tsv'),('Veu i soroll','results/audit/voice.tsv  ·  results/audio_stress/'),('Limitacions i lliurament','docs/auditoria_entrega.md  ·  docs/veu.md')]):
    y=598+i*26
    txt(44,y,l,9.5,'B',teal);txt(212,y,r,9.3,'R',ink)
para(44,741,'Fonts internes: enunciat R1 d’IDIBELL, presentació de dades i biaixos d’A. Caravaca Puchades, PRO-ACT i VOC-ALS. Resultats de validació interna de l’equip.',500,9,13,gray)
done()
c.save()
