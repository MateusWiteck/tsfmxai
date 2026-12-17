"""Build three A4 posters. Run: python report/posters_a4/build.py

Requires reportlab and pymupdf. PDFs and review images go to outputs/posters_a4.
Content sources: report/slides/index.html (fields-a, method-study-a/b,
explainability); report/poster_a1/index.html (What this tool opens up);
report/english/chapters/02_research_goal.tex and 11_conclusion_and_future_work.tex.
Paper identities follow references/library.bib, including SHAPformer (2026).
Reviewed evidence: references/generator/*, references/explosion_treatment/*,
references/benchmarking/2023_no_train_no_gain.md and related-work chapters.
"""
from pathlib import Path
import math
import pymupdf
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'outputs/posters_a4'
OUT.mkdir(parents=True, exist_ok=True)
FONTS = Path('C:/Windows/Fonts')
for name, filename in [('Regular', 'arial.ttf'), ('Bold', 'arialbd.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / filename)))
pdfmetrics.registerFontFamily('Regular', normal='Regular', bold='Bold')
W, H = A4
INK = '#17343D'
MUTED = '#526B73'
TEAL = '#087E83'
PURPLE = '#7351A0'
ORANGE = '#B5682C'
BLUE = '#346CA0'
GREEN = '#547744'
M = 34
CW = W - 2*M

def rect(c, x, y, w, h, fill, radius=10):
    c.setFillColor(HexColor(fill))
    c.roundRect(x, H-y-h, w, h, radius, stroke=0, fill=1)

def text(c, s, x, y, w, size=11, color=INK, bold=False, leading=None):
    style = ParagraphStyle('p', fontName='Bold' if bold else 'Regular', fontSize=size,
                           leading=leading or size*1.32, textColor=HexColor(color))
    p = Paragraph(s, style)
    _, h = p.wrap(w, H)
    assert y+h < H-25, (s, y, h)
    p.drawOn(c, x, H-y-h)
    return h

def line(c, x1, y1, x2, y2, color=TEAL, width=1):
    c.setStrokeColor(HexColor(color)); c.setLineWidth(width)
    c.line(x1, H-y1, x2, H-y2)

def arrow(c, x1, y1, x2, y2, color=TEAL):
    line(c,x1,y1,x2,y2,color,1.4)
    a=math.atan2(y2-y1,x2-x1)
    for b in [-0.5,0.5]:
        line(c,x2,y2,x2-6*math.cos(a+b),y2-6*math.sin(a+b),color,1.4)

def base(filename, num, kicker, title, sub):
    c=canvas.Canvas(str(OUT/filename), pagesize=A4)
    c.setTitle(title); c.setAuthor('Mateus Witeck | tsfmxai')
    rect(c,0,0,W,7,TEAL,0)
    text(c, 'TSFMXAI / '+kicker.upper(),M,28,CW,9,TEAL,True)
    text(c,title,M,52,CW,30,INK,True,33)
    text(c,sub,M,128,CW,11.5,MUTED)
    line(c,M,781,W-M,781,'#D8E3E5')
    text(c,'Mateus Witeck  •  PoliUSP / PoliTO',M,793,350,8.5,MUTED)
    text(c,f'{num} / 3',W-65,793,40,8.5,TEAL,True)
    return c

def finish(c):
    c.showPage(); c.save()

def papers():
    c=base('01_papers_base.pdf',1,'Fundamentação','Papers que sustentam<br/>o nosso trabalho','Cinco áreas convergem em um gerador multivariado com mecanismos conhecidos.')
    groups=[
      (TEAL,'Modelos fundacionais e priors sintéticos','2025_chronos_2_from_univariate_to_universal_forecasting',[
       ('Chronos-2 · Ansari et al., 2025','Modelo de previsão; tarefas multivariadas sintéticas.'),
       ('TimePFN · Taga et al., 2025','LMC-Synth: receita multivariada de comparação.'),
       ("Mix, Don’t Pick · Nagpal et al., 2026",'Composição do corpus como variável experimental.')]),
      (PURPLE,'Regressão simbólica e descoberta de equações','01_2022_dascoli_deep_symbolic_regression_for_recurrent_sequences',[
       ('D’Ascoli et al., 2022','Sortear recorrências e gerar sequências pareadas.'),
       ('ODEFormer · D’Ascoli et al., 2024','Equações simbólicas para sistemas contínuos.')]),
      (BLUE,'Estabilidade e estacionariedade','2023_heaps_enforcing_stationarity_through_the_prior_in_vector_autoregressions',[
       ('Shao &amp; Wu, 2007','Condições de contração em momento.'),
       ('Heaps, 2023','Parametrização de modelos VAR estacionários.'),
       ('Tran, Rüffer &amp; Kellett, 2019','Contração e noções de convergência discreta.')]),
      (GREEN,'Metodologia de treinamento e avaliação','2023_no_train_no_gain',[
       ('No Train No Gain · Kaddour et al., 2023','Comparações sob orçamento fixo de computação.'),
       ('Nossa adaptação','Igualar exposição ou tempo de máquina, incluindo geração.')]),
      (ORANGE,'Explicabilidade com referência conhecida','2021_benchmarking_attention_based_interpretability_of_deep_learning_in_multivariate_time_series_predictions',[
       ('Barić et al., 2021','Interações conhecidas para avaliar explicações.'),
       ('SHAPformer · Hertel et al., 2026','Valores SHAP de referência obtidos do gerador.'),
       ('CrossScaleNet · Delibasoglu &amp; Heintz, 2025','Saliência avaliada em regiões relevantes conhecidas.')])]
    for i,(color,title,img,items) in enumerate(groups):
        y=182+i*108
        rect(c,M,y,CW,100,'#F1F5F5')
        rect(c,M,y,4,100,color,0)
        image=ROOT/'report/slides/img/papers'/f'{img}.jpg'
        c.drawImage(str(image),M+13,H-y-90,width=57,height=78,preserveAspectRatio=True,anchor='c',mask='auto')
        x=M+83
        text(c,title,x,y+9,CW-96,11.2,color,True)
        yy=y+29
        for name,desc in items:
            h=text(c,f'<b>{name}</b> — {desc}',x,yy,CW-96,8.7,leading=11.3)
            yy+=h+2
    text(c,'A contribuição: unir geração, treinamento e avaliação mantendo a equação que produziu cada canal recorrente.',M,731,CW,11,TEAL,True)
    text(c,'Seleção do slide “Five fields, one generator”. Referências: references/library.bib.',M,764,CW,7.1,MUTED)
    finish(c)

def methodology():
    c=base('02_metodologia.pdf',2,'Metodologia','Gerar séries.<br/>Preservar mecanismos.','Um mesmo sistema sintético fornece dados para treinar e uma referência para avaliar explicações.')
    steps=[('01','Construir o sistema','Combinar padrões univariados do KernelSynth com canais definidos por equações. Controlar fontes, defasagens, operadores e ruído.'),
           ('02','Estabilizar e inicializar','Aplicar o tratamento adequado à família de equações. Registrar a lei inicial: estabilidade e início estacionário exigem condições próprias.'),
           ('03','Simular e recortar janelas','Executar as recorrências e guardar equações, configuração e sementes. Separar histórico e futuro; verificar validade numérica.')]
    for i,(n,title,body) in enumerate(steps):
        y=184+i*88
        rect(c,M,y,CW,73,'#F0F6F5')
        text(c,n,M+13,y+14,40,22,TEAL,True)
        text(c,title,M+61,y+10,CW-76,13,INK,True)
        text(c,body,M+61,y+31,CW-78,10,leading=13)
        if i<2: arrow(c,W/2,y+75,W/2,y+85)
    y=452
    rect(c,M,y,CW,57,INK)
    text(c,'DUAS SAÍDAS DO MESMO GERADOR',M+14,y+9,CW-28,9,'#99D8CF',True)
    text(c,'Séries observadas + equações registradas',M+14,y+27,CW-28,15,'#FFFFFF',True)
    gap=14; w=(CW-gap)/2
    for x in [M,M+w+gap]: arrow(c,x+w/2,512,x+w/2,530)
    rect(c,M,535,w,174,'#F0F6F5')
    rect(c,M+w+gap,535,w,174,'#F5F1F8')
    text(c,'TREINAR E PREVER',M+13,548,w-26,11,TEAL,True)
    text(c,'Chronos-2 com pesos aleatórios; comparar o prior proposto com LMC-Synth.',M+13,572,w-26,10.3)
    text(c,'<b>Estudo A:</b> mesma exposição.<br/><b>Estudo B:</b> 10 h na mesma máquina, com geração incluída.',M+13,619,w-26,10.3)
    text(c,'Previsão zero-shot em cinco datasets reais; erro e custo de entrega.',M+13,671,w-26,9.5)
    x=M+w+gap+13
    text(c,'USAR AS EQUAÇÕES',x,548,w-26,11,PURPLE,True)
    text(c,'<b>Supervisão auxiliar:</b> prever uma representação da equação durante o pré-treinamento.',x,572,w-26,10.3)
    text(c,'<b>Benchmark de XAI:</b> comparar atribuições com canais e defasagens diretos da equação.',x,625,w-26,10.3)
    text(c,'Experimento separado: Chronos-2 público congelado, previsão de um passo.',x,678,w-26,9.5)
    text(c,'Equação → dependências diretas conhecidas → referência de avaliação',M,726,CW,12,TEAL,True)
    text(c,'Acordo com o processo gerador não garante fidelidade interna ao modelo. Estudos de previsão com uma semente por braço; incerteza ainda a quantificar.',M,749,CW,8.8,MUTED)
    finish(c)

def future():
    c=base('03_what_this_opens.pdf',3,'What this opens','O que este trabalho<br/>torna possível','Conhecer e variar os mecanismos permite construir problemas controlados para novas pesquisas.')
    rect(c,M,182,CW,51,INK)
    text(c,'BASE DISPONÍVEL',M+13,190,CW-26,8.5,'#99D8CF',True)
    text(c,'Gerador híbrido + equações retidas + sementes reproduzíveis',M+13,207,CW-26,12.4,'#FFFFFF',True)
    items=[
      (TEAL,'01','Currículo de aprendizagem','Do simples ao complexo','Aumentar gradualmente defasagens, interações e complexidade das equações. Testar se essa progressão melhora a transferência.'),
      (PURPLE,'02','Recuperação simbólica','Da representação à equação','Decodificar a saída auxiliar em uma equação explícita e compará-la à equação verdadeira. Avaliar estrutura e reprodução da dinâmica.'),
      (BLUE,'03','Explicabilidade ampliada','De pais diretos a efeitos propagados','Estender para mecanismos não lineares e vários horizontes. Usar simulações pareadas, com o mesmo ruído, para medir efeitos de intervenções.'),
      (ORANGE,'04','Mudanças de regime','Trocar a regra em um instante conhecido','Alternar equações por regras controladas. Medir a adaptação da previsão e verificar se as explicações acompanham a mudança.'),
      (GREEN,'05','Patches adaptativos','Mais resolução onde a dependência exige','Usar as dependências registradas para orientar a divisão de blocos temporais. Comparar erro e tempo total com patches de tamanho fixo.')]
    for i,(color,n,title,tag,body) in enumerate(items):
        y=248+i*92
        rect(c,M,y,CW,82,'#F2F5F5')
        text(c,n,M+12,y+13,38,20,color,True)
        text(c,title,M+59,y+9,CW-73,13,color,True)
        text(c,tag,M+59,y+29,CW-73,9,INK,True)
        text(c,body,M+59,y+44,CW-75,9.8,leading=12.5)
    text(c,'POSSIBILIDADES DE PESQUISA',M,724,CW,9,TEAL,True)
    text(c,'As extensões acima são propostas a investigar. A base permite testar cada hipótese com mecanismos e critérios de acerto conhecidos.',M,744,CW,10.5,MUTED)
    finish(c)

if __name__=='__main__':
    papers(); methodology(); future()
    for path in sorted(OUT.glob('*.pdf')):
        doc=pymupdf.open(path)
        assert len(doc)==1
        assert abs(doc[0].rect.width-W)<0.1 and abs(doc[0].rect.height-H)<0.1
        assert '\ufffd' not in doc[0].get_text()
        doc[0].get_pixmap(matrix=pymupdf.Matrix(1.5,1.5)).save(str(path.with_suffix('.png')))
        print(f'OK: {path.name} | 1 page | A4 | {len(doc[0].get_text())} text characters')
