"""Assemble the checked development edition independently of the unsealed benchmarks."""
from pathlib import Path
import hashlib,json
from pypdf import PdfReader
from . import method,evidence,design,prior,draws,screens,refinement,systems,timing,locations,chat_large,choices,alternatives,dialogue_choices
from .typeset import Book,LEFT,RIGHT,BLUE,DIM,WARM,INK,LIGHT,H,PINS,result

SECTIONS=[
    ('Motivation and prior work',[method.history,prior.context]),
    ('Representation and reconstruction',[evidence.layout,method.calibration_loss,method.search]),
    ('Evaluation design',[design.split,design.tasks,design.selection]),
    ('Small-model experiments',[screens.screens,evidence.calibration,screens.curves,screens.context,
        refinement.chat,refinement.recovery,draws.draws,draws.selectors,alternatives.levels,alternatives.allocation]),
    ('Group range and scale allocation',[evidence.swap,draws.census,locations.overlap,refinement.scaling,
        chat_large.dialogues,chat_large.transfer,choices.bases,dialogue_choices.dialogues,dialogue_choices.small,dialogue_choices.large]),
    ('Storage and implementation',[systems.storage,systems.movement,timing.kernels,systems.arithmetic,locations.protocol]),
    ('Primary sources',[prior.sources])]

def front(b):
    b.start('Development edition')
    b.text(LEFT,104,'How many bits should a scale get?', 'SerifBold',30,INK,width=506)
    b.text(LEFT,135,'Group range and activation-aware quantization of SmolLM2','Sans',16,BLUE,width=506)
    b.rule(160,color=BLUE,weight=1)
    b.text(LEFT,184,'Michel Nivard’s WalshLM project','SansBold',11.4,INK)
    b.text(LEFT,203,'Experiments, software and drafting with OpenAI Codex','Sans',10.8,DIM)
    b.y=224
    b.head('Research question')
    b.para('When 32 consecutive weights must fit into 10, 12 or 18 bytes, a larger group scale costs bits that could otherwise describe the weights. We study which groups benefit from that trade and how much the answer depends on the calibration data, objective, model size and instruction tuning.')
    base=result('range-quality-SmolLM2-1.7B')
    item,=[r for r in base['rows'] if r['method']=='w4-wide']
    old=item['references']['legacy']['total']
    new=item['summary']['total']
    n=result('intervention-census-SmolLM2-1.7B')['extended']
    b.head('A failure that appeared at the larger scale')
    b.para(f"On the first 1.7B Base development draw, a wider scale reduced 4.5-bit perplexity from {old['perplexity']:.3f} to {new['perplexity']:.3f} without increasing the payload. Only {n:,} of 50.3 million groups used that extra range. A controlled swap recovered much of the gain on Base and failed to do so on Instruct. We compare these fits against the same source model and both original and treatment-matched NVFP4.")
    b.head('Reading guide')
    b.y+=5
    start=2
    for name,sections in SECTIONS:
        b.rule(b.y)
        b.text(LEFT,b.y+15,name,'Sans',10.8,INK)
        b.text(RIGHT,b.y+15,str(start),'SansBold',10.8,BLUE,'right')
        b.c.linkRect('',f'p{start}',(LEFT,H-b.y-22,RIGHT,H-b.y),relative=0,thickness=0)
        b.y+=24
        start+=len(sections)
    b.rule(b.y)
    b.y+=16
    b.note('Working draft. The comparisons here use development data or synthetic inputs. They cannot establish performance on the locked benchmarks. Calibration draws and timing runs are separate sources of variability. The public repository records the protocol and the commands for checking each result.')
    b.text(LEFT,b.y+12,'github.com/MichelNivard/WalshLM','SansBold',10.3,BLUE)
    b.c.linkURL('https://github.com/MichelNivard/WalshLM',(LEFT,H-b.y-17,260,H-b.y+3),relative=0,thickness=0)
    b.y+=18

def verify(path,draft=True):
    pdf=PdfReader(path,strict=True)
    links=set()
    pages=[]
    for i,p in enumerate(pdf.pages):
        content=p.extract_text()
        if 'WALSHLM' not in content or len(content)<320:raise ValueError(('short page',i))
        if draft!=('WORKING DRAFT' in content):raise ValueError(('edition',i))
        if any(s in content for s in ('\ufffd','\x00','file://')):raise ValueError(('page encoding',i))
        if (p.mediabox.width,p.mediabox.height)!=(612,792):raise ValueError('geometry')
        for ref in p.get('/Annots',[]):
            a=ref.get_object().get('/A',{})
            if a.get('/URI'):links.add(str(a['/URI']))
        pages.append(hashlib.sha256(content.encode()).hexdigest())
    inputs=json.loads(path.with_suffix('.inputs.json').read_bytes())
    for name,h in inputs.items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:raise ValueError('changed input '+name)
    refs=json.loads(Path('paper/references.json').read_bytes())
    if not {r[-1] for r in refs}<=links:raise ValueError('missing references')
    print(len(pages),'pages,',len(links),'unique links,',len(inputs),'verified inputs')
    return pages

def build():
    PINS.clear()
    path=Path('.local/paper-draft/WalshLM-development.pdf')
    b=Book(path,True)
    front(b)
    for name,sections in SECTIONS:
        for section in sections:section(b)
    b.finish()
    verify(path)

if __name__=='__main__':build()

