"""Deterministic vector PDF production. Body, figures and tables are typeset together."""
from pathlib import Path
import os,json,hashlib
from reportlab.pdfgen import canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph

PINS={}
def read(path):
    data=Path(path).read_bytes()
    PINS[str(path)]=hashlib.sha256(data).hexdigest()
    return json.loads(data)

def result(name):return read('results/'+name+'.json')

W,H=612,792
LEFT,RIGHT=53,559
WIDTH=RIGHT-LEFT
INK='#162934'
BLUE='#11606C'
LIGHT='#E2EFF0'
DIM='#4A5E69'
RULE='#BCCDD2'
WARM='#9A4829'
CREAM='#F6F1EC'

def fonts():
    base=Path(os.environ.get('WALSH_FONTS','/usr/share/fonts/truetype/liberation'))
    for name in ['Serif','Sans','Mono']:
        for style in ['Regular','Bold','Italic','BoldItalic']:
            label=name if style=='Regular' else name+style
            fm.registerFont(TTFont(label,base/('Liberation'+name+'-'+style+'.ttf')))
        fm.registerFontFamily(name,normal=name,bold=name+'Bold',italic=name+'Italic',boldItalic=name+'BoldItalic')

class Book:
    def __init__(self,path,draft):
        fonts()
        self.draft=draft
        self.n=0
        self.file=Path(path)
        self.file.parent.mkdir(parents=True,exist_ok=True)
        self.c=canvas.Canvas(str(path),pagesize=(W,H),pageCompression=1,invariant=1)
        self.c.setTitle('WalshLM | Group range and activation-aware quantization of SmolLM2')
        self.c.setAuthor('WalshLM research project')
        self.c.setCreator('WalshLM paper source')
        self.c.setSubject('Stored bits, token prediction, response generation and deployed inference')
    def text(self,x,y,s,font='Sans',size=10,color=INK,align='left',width=None):
        s=str(s)
        span=fm.stringWidth(s,font,size)
        if width is not None and span>width+.25:raise ValueError(('text width',s,span,width))
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font,size)
        {'right':self.c.drawRightString,'center':self.c.drawCentredString,'left':self.c.drawString}[align](x,H-y,s)
    def rule(self,y,x=LEFT,end=RIGHT,color=RULE,weight=.5):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(weight)
        self.c.line(x,H-y,end,H-y)
    def rect(self,x,y,w,h,fill):
        self.c.setFillColor(HexColor(fill))
        self.c.rect(x,H-y-h,w,h,fill=1,stroke=0)
    def end(self):
        if self.y>747:raise ValueError(('overflow',self.n,self.y))
        print('page',self.n,'bottom',round(self.y))
        self.rule(751)
        self.text(LEFT,766,'WALSHLM    /    RESEARCH REPORT' if not self.draft else 'WALSHLM    /    WORKING DRAFT', 'SansBold',8.4,DIM)
        self.text(RIGHT,766,self.n,'SansBold',9,INK,'right')
        self.c.showPage()
    def start(self,label,title=None):
        if self.n:self.end()
        self.n+=1
        self.c.bookmarkPage('p'+str(self.n))
        self.c.addOutlineEntry(title or label,'p'+str(self.n))
        self.text(LEFT,36,'WALSHLM','SansBold',10.4,BLUE)
        self.text(RIGHT,36,label.upper(),'SansBold',8.7,DIM,'right',377)
        self.rule(46,color=BLUE,weight=1)
        self.y=62
        if title:
            self.text(LEFT,self.y+19,title,'SerifBold',23.8,INK,width=WIDTH)
            self.y+=32
    def para(self,text,font='Serif',size=11.6,leading=15.1,color=INK,space=8):
        style=ParagraphStyle('copy',fontName=font,fontSize=size,leading=leading,
            textColor=HexColor(color),splitLongWords=False)
        p=Paragraph(text,style)
        _,h=p.wrap(WIDTH,700)
        p.drawOn(self.c,LEFT,H-self.y-h)
        self.y+=h+space
    def head(self,s):
        self.y+=6
        self.text(LEFT,self.y+12,s,'SansBold',12,BLUE,width=WIDTH)
        self.y+=19
    def note(self,s):
        self.para(s,'Sans',9.4,12.4,DIM,9)
    def formula(self,text):
        self.rect(LEFT,self.y,WIDTH,25,LIGHT)
        self.text(LEFT+10,self.y+16,text,'Mono',10.1,BLUE,width=WIDTH-18)
        self.y+=33
    def table(self,headers,rows,widths,accent=(),height=17,size=9.6):
        if sum(widths)!=WIDTH or len(headers)!=len(widths):raise ValueError('table width')
        self.rule(self.y,color=BLUE,weight=.9)
        for i,row in enumerate([headers,*rows]):
            if len(row)!=len(headers):raise ValueError(row)
            active=i>0 and i-1 in accent
            if active:self.rect(LEFT,self.y,WIDTH,height,LIGHT)
            x=LEFT
            for j,(cell,w) in enumerate(zip(row,widths)):
                font='SansBold' if active or i==0 else 'Sans'
                color=BLUE if active or i==0 else INK
                self.text(x+6 if not j else x+w-6,self.y+height*.5+size*.335,cell,font,size,color,
                          'right' if j else 'left',w-10)
                x+=w
            self.y+=height
            self.rule(self.y,color=BLUE if i in (0,len(rows)) else RULE,weight=.5 if i in (0,len(rows)) else .28)
        self.y+=7
    def finish(self):
        self.end()
        self.c.save()
        self.file.with_suffix('.inputs.json').write_text(json.dumps(PINS,indent=2,sort_keys=True)+'\n')
