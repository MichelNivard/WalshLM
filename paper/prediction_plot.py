"""Plot three kinds of prediction changes on an identical scale for all four checkpoints."""
import csv,sys,hashlib
from pathlib import Path
from .range_plot import Canvas,INK,DIM,TEAL,WASH,PEACH
from scripts.quality_tables import read,close,require
from scripts.scoreboard import order

RED='#A84928'
GREY='#798E9E'
RATES=('4.5','3','2.5')
COLORS=[RED,TEAL,GREY]
CATEGORIES=['lost','gained','wrong_different']
LEGEND=['Correct to wrong','Wrong to correct','Different wrong answer']
SOURCE=Path('results/prediction-changes.csv')
MAX=35

def series(key):
    methods=read('configs/locked.json')['boards'][key]['methods']
    d=read('results/choices/'+key+'.json')
    labels={'bf16':'BF16','original':'Original NVFP4'}
    codes={}
    for tag in order(d):
        if 'nll' in tag:continue
        if tag.startswith('matched'):
            codes[tag]=chr(ord('A')+len(codes))
            labels[tag]='NVFP4 '+codes[tag]+(' *' if methods[tag]==methods['strongest'] else '')
        if tag=='strongest' and not any(methods[k]==methods[tag] for k in codes):labels[tag]='NVFP4 selected *'
        if tag in RATES:labels[tag]=f"{tag} bits  /  fit {codes[d['methods'][tag]['match']]}"
    with SOURCE.open() as f:
        rows={r['method']:r for r in csv.DictReader(f) if r['checkpoint']==key}
    out=[]
    for tag,name in labels.items():
        r=rows[tag]
        parts=[100*int(r[k])/int(r['targets']) for k in CATEGORIES]
        close(sum(parts),100-float(r['agreement_pct']))
        close(parts[1]-parts[0],float(r['accuracy_delta_pp']))
        require(sum(parts)<=MAX,'extend common axis')
        out.append((tag,name,parts,[f"{float(r['perplexity']):.3f}",f"{float(r['agreement_pct']):.2f}",f"{float(r['accuracy_pct']):.2f}"]))
    return out,rows

def draw(size,paint):
    for i,tag in enumerate(['Base','Instruct']):
        key='SmolLM2-'+size+('' if i==0 else '-Instruct')
        cases,rows=series(key)
        y=0 if i==0 else 184
        paint.text(0,y+11,tag+'   /   '+format(int(rows['bf16']['targets']),',')+' targets',10.7,TEAL,True)
        y+=29
        x=101
        width=237
        cols=(396,452,506)
        paint.text(0,y,'Model',8.8,DIM,True)
        paint.text(x,y,'Share of all targets',8.8,DIM,True)
        paint.text(x+width,y,str(MAX)+'%',8.5,DIM,True,True)
        for pos,s in zip(cols,['PPL','Agree %','Acc. %']):paint.text(pos,y,s,8.8,DIM,True,True)
        paint.line(0,y+4,506,y+4,TEAL)
        for t,name,parts,stats in cases:
            y+=17
            if t in RATES:paint.rect(0,y-11.8,506,16.9,WASH)
            if t=='original':paint.rect(0,y-11.8,506,16.9,PEACH)
            bold=t in RATES or t=='original'
            paint.text(3,y,name,8.9,INK,bold)
            paint.rect(x,y-6.7,width,6.6,'#E6EAED')
            left=x
            for v,color in zip(parts,COLORS,strict=True):
                z=v*width/MAX
                if z:paint.rect(left,y-6.7,z,6.6,color)
                left+=z
            for pos,s in zip(cols,stats):paint.text(pos,y,s,9.3,INK,bold,True)
        paint.line(0,y+6,506,y+6,TEAL)
        require(y+6<=207+184*i,'panel height')

def svg(size):
    title='When compression changes the next token'
    desc='Stacked bars run from zero to 35% of all targets. Accuracy changes by the teal fraction minus the rust fraction. Each row gives perplexity, teacher agreement and next-token accuracy.'
    foot=923 if size=='135M' else 855
    c=Canvas(title,desc,1096,foot+104)
    c.text(42,53,title,30,INK,True)
    c.text(1054,52,size+'    /    HELD OUT',17,TEAL,True,True)
    for x,s,hue in zip([42,354,666],LEGEND,COLORS,strict=True):
        c.rect(x,89,29,14,hue)
        c.text(x+40,103,s,19,INK)
    class Paint:
        def text(self,x,y,s,size,col,bold=False,end=False):c.text(x*2+42,y*2+135,s,size*2,col,bold,end)
        def rect(self,x,y,w,h,color):c.rect(x*2+42,y*2+135,w*2,h*2,color)
        def line(self,x,y,x2,y2,color):c.line(x*2+42,y*2+135,x2*2+42,y2*2+135,color)
    draw(size,Paint())
    c.text(42,foot,'Each bar starts at zero. Its length equals the fraction of top predictions that differ from BF16.',18,DIM)
    c.text(42,foot+31,'Accuracy changes by the share corrected minus the share lost. Gray changes leave both predictions wrong.',18,DIM)
    c.text(42,foot+62,'Letters identify matched NVFP4 fits. The asterisk marks the NVFP4 choice on development data.',18,DIM)
    return c.render()

def page(b,size):
    from .typeset import LEFT,PINS
    PINS[str(SOURCE)]=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    b.start('Locked benchmarks   /   disagreements',size+' predictions that changed')
    b.para('Every change in the most probable token has one of three outcomes. All bars start at zero and use the same scale. The full colored length is the disagreement rate against BF16.')
    for x,s,hue in zip([0,154,310],LEGEND,COLORS,strict=True):
        b.rect(x+LEFT,b.y+4,13,7,hue)
        b.text(x+LEFT+19,b.y+11,s,'Sans',9.4,INK)
    b.y+=24
    class Paint:
        def text(self,x,y,s,size,col,bold=False,end=False):
            b.text(x+LEFT,y+b.y,s,'SansBold' if bold else 'Sans',size,col,'right' if end else 'left',96 if x==3 else None)
        def rect(self,x,y,w,h,color):b.rect(x+LEFT,y+b.y,w,h,color)
        def line(self,x,y,x2,y2,color):b.rule(b.y+y,LEFT+x,LEFT+x2,color)
    draw(size,Paint())
    b.y+=390 if size=='135M' else 356
    b.note('Gray counts changes where both models miss the observed token. The change in accuracy is the teal share minus the rust share. Letters denote matched NVFP4 treatments and the asterisk denotes the NVFP4 development selection.')
    b.head('A closer look at 3 bits')
    notes=[]
    for v in ('','-Instruct'):
        r=series('SmolLM2-'+size+v)[1]['3']
        notes.append(f"On {'Instruct' if v else 'Base'}, {int(r['disagreements']):,} predictions changed. The student lost {int(r['lost']):,} correct answers and recovered {int(r['gained']):,} teacher errors. Among the changes, {int(r['high_margin_flips']):,} had a teacher logit gap above 0.5.")
    b.para(' '.join(notes))
    b.note('The logit gap is the difference between the two largest BF16 logits at that position. The gap threshold is descriptive. These counts do not test whether a generated continuation is acceptable.')

def main(verify):
    for size in ('135M','1.7B'):
        p=Path('figures')/('prediction-changes-'+size+'.svg')
        s=svg(size)
        if verify:require(p.read_text()==s,'changed figure')
        else:p.write_text(s)
        print(p)
if __name__=='__main__':main('--verify' in sys.argv)

