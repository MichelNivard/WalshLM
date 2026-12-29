"""Generate accessible, self-contained development plots from the 24 per-layout reports."""
from pathlib import Path
import math,sys
from xml.sax.saxutils import escape
from xml.etree import ElementTree as ET
from .post import get

INK='#162934'
DIM='#465D68'
RULE='#CBDCDD'
AMP='#946020'
TEAL='#11616B'
GRAY='#708791'
PEACH='#F8EDDD'
WASH='#E4F1F1'
WHITE='#FFFFFF'

class Canvas:
    def __init__(self,title,desc,w,h):
        self.items=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" role="img" aria-labelledby="title description">',
            f'<title id="title">{escape(title)}</title>',f'<desc id="description">{escape(desc)}</desc>']
        self.rect(0,0,w,h,WHITE)
    def rect(self,x,y,w,h,fill):
        self.items.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" fill="{fill}"/>')
    def line(self,x,y,x2,y2,stroke=RULE,dash=False):
        pattern=' stroke-dasharray="4 4"' if dash else ''
        self.items.append(f'<line x1="{x:.3f}" y1="{y}" x2="{x2:.3f}" y2="{y2}" stroke="{stroke}" stroke-width="1.5"{pattern}/>')
    def text(self,x,y,s,size=18,color=INK,bold=False,end=False):
        weight=700 if bold else 400
        align='end' if end else 'start'
        self.items.append(f'<text x="{x:.3f}" y="{y}" font-family="Liberation Sans, Arial, sans-serif" font-size="{size}" font-weight="{weight}" text-anchor="{align}" fill="{color}">{escape(str(s))}</text>')
    def render(self):
        svg='\n'.join(self.items+['</svg>',''])
        ET.fromstring(svg)
        return svg

def panel(size,chat):
    key='SmolLM2-'+size+('-Instruct' if chat else '')
    data=get('range-quality-'+key)
    rows={r['method']:r for r in data['rows']}
    top=rows['w4-wide']['references']
    n=top['bf16']['total']['n']
    baseline=top['original']['total']['agreement_pct']
    title=f"SmolLM2 {size} {'Instruct' if chat else 'Base'}"
    subtitle='Assistant content on reference histories' if chat else 'Plain text and code'
    subtitle+=f'   ·   {n:,} targets   ·   8,192 calibration tokens per stage'
    c=Canvas(title+' development results','Each bar shows BF16 top-choice agreement from 0 to 100%. The dashed line marks original NVFP4. Text columns give perplexity, agreement and observed-token accuracy. '+('Pass counts successes on 96 generated replies.' if chat else ''),1120,846)
    c.text(32,41,title,28,INK,True)
    c.text(1088,39,'DEVELOPMENT    /    FIRST DRAW',15,TEAL,True,True)
    c.text(32,73,subtitle,18,DIM)
    x=253
    width=401 if chat else 463
    coords=[754,863,993,1088] if chat else [822,956,1088]
    c.text(32,111,'Projection layout',17,TEAL,True)
    c.text(x,111,'Agreement with BF16',17,TEAL,True)
    c.text(x+width,111,'100%',15,DIM,False,True)
    for pos,name in zip(coords,['PPL ↓','Agree %','Accuracy %','Pass']):c.text(pos,111,name,17,TEAL,True,True)
    c.line(32,122,1088,122,TEAL)
    def add(y,name,d,color,style=False,bg=None):
        t=d['total']
        if t['n']!=n:raise ValueError('panel changed')
        for field,count in [('agreement_pct','matches'),('accuracy_pct','correct')]:
            if abs(100*t[count]/n-t[field])>1.e-7:raise ValueError('rates')
        if not math.isclose(math.exp(t['nll']),t['perplexity']):raise ValueError('perplexity')
        if bg:c.rect(24,y-25,1072,34,bg)
        c.text(32,y,name,18,INK,style)
        c.rect(x,y-13,width,9,'#E7ECEE')
        c.rect(x,y-13,width*t['agreement_pct']/100,9,color)
        mark=x+width*baseline/100
        c.line(mark,y-24,mark,y+8,AMP,True)
        values=[f"{t['perplexity']:.3f}",f"{t['agreement_pct']:.2f}",f"{t['accuracy_pct']:.2f}"]
        if chat:
            passed=round(d['primary']*96)
            if passed!=sum(round(v*32) for v in d['generated_scores'].values()):raise ValueError('unpaired prompt checks')
            values.append(str(passed))
        for pos,s in zip(coords,values,strict=True):c.text(pos,y,s,18,INK,style,True)
    add(151,'BF16',top['bf16'],INK)
    add(186,'Original NVFP4',top['original'],AMP,True,PEACH)
    for j,(mode,rate) in enumerate([('w4','4.5'),('pair','3'),('w2','2.5')]):
        a,b=[rows[mode+'-'+r] for r in ('wide','page')]
        refs=a['references']
        if dict(refs,wide=a['summary'])!=b['references'] or any(refs[k]!=top[k] for k in ('bf16','original')):raise ValueError('reference mismatch')
        y=225+j*178
        c.text(32,y,rate+' BITS',15,TEAL,True)
        c.line(137,y-6,1088,y-6)
        for i,(tag,d,color) in enumerate([('Matched NVFP4',refs['matched'],AMP),('Fixed range',refs['legacy'],GRAY),
            ('Wide range',a['summary'],TEAL),('Dynamic page',b['summary'],TEAL)]):
            add(y+33+34*i,tag,d,color,False,WASH if i==3 else None)
    c.line(32,743,1088,743,TEAL)
    c.text(32,773,'Bars start at 0%. The dashed line marks original NVFP4. Matched NVFP4 always costs 4.5 projection bits.',17,DIM)
    c.text(32,797,'Accuracy counts correct next tokens. '+('Pass counts successes on 96 generated replies.' if chat else 'Agreement can include incorrect predictions.'),17,DIM)
    c.text(32,821,'All three layouts use the same number of bytes at each rate. These are development fits.',17,DIM)
    return c.render()

def main(verify):
    dest=Path('figures')
    if not verify:dest.mkdir(exist_ok=True)
    for size in ('135M','1.7B'):
        for chat in [False,True]:
            out=dest/f"range-{size}-{'Instruct' if chat else 'Base'}.svg"
            text=panel(size,chat)
            if verify:
                if out.read_text()!=text:raise ValueError(out)
            else:out.write_text(text)
            print(out)
if __name__=='__main__':main('--verify' in sys.argv)

