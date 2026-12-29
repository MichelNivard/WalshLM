"""Source, window and response-boundary comparisons on separate common-prefix panels."""
from .locked import Board,RATES,KEYS,interval
from scripts.quality_tables import require

def columns(b,p,groups):
    names=['Model']
    for label,field,split in groups:
        n=p.tok('bf16',field,split)['n']
        names.append(f"{label}  /  {n:,}")
    data=[]
    for tag in p.main:
        row=[p.compact(tag)]
        for label,field,split in groups:
            require(p.tok(tag,field,split)['n']==p.tok('bf16',field,split)['n'],'panel size')
            row.append('  /  '.join(p.quality(tag,field,split)))
        data.append(row)
    b.table(names,data,[110,132,132,132],height=16.7,size=8.9,accent=[p.main.index(tag) for tag in RATES])

def base(b,p):
    b.start('Locked benchmarks   /   plain text and code',p.name+' by source and context')
    b.para('The main average pools equal numbers of predictions from two sources. Each cell below contains <b>perplexity / BF16 agreement % / accuracy %</b>. Column headers give the source or length and the number of targets. The asterisk denotes the selected NVFP4 fit.')
    b.head('The two primary domains and a historical check')
    columns(b,p,[('C4','domain/c4','main'),('GitHub','domain/github','main'),('WikiText-2','primary','continuity')])
    b.note('WikiText-2 uses the raw test split joined with double line breaks and tokenized without inserted special tokens. We include the final partial window and skip predictions across the 298 non-overlapping 1,024-token windows. The historical pilot used a smaller panel.')
    b.head('The primary domains grouped by window length')
    columns(b,p,[(name,'context/'+str(n),'main') for n,name in [(1024,'1,024'),(2048,'2,048'),(4096,'4,096')]])
    b.note('The length groups contain different documents. The drop in absolute perplexity with length can reflect document selection and the fraction of tokens near the start. Only within-column comparisons hold the input fixed.')
    b.head('Interpreting the pooled loss')
    z=[p.effects('3','bf16',name)['relative_perplexity_pct']['estimate'] for name in ('domain-c4','domain-github')]
    wiki=p.effects('3','original','pooled','continuity')
    main=p.effects('3','original')
    b.para(f"At 3 bits the relative perplexity increase over BF16 was {z[0]:.2f}% on C4 and {z[1]:.2f}% on GitHub. Equal token counts give the two domains equal weight in mean log loss. Exponentiating gives their geometric mean perplexity.")
    b.para(f"Compared with original NVFP4, the 3-bit perplexity change was {main['relative_perplexity_pct']['estimate']:+.2f}% on the primary panel and {wiki['relative_perplexity_pct']['estimate']:+.2f}% on WikiText-2. The corresponding accuracy changes were {main['accuracy_pp']['estimate']:+.2f} and {wiki['accuracy_pp']['estimate']:+.2f} percentage points. The historical check stays separate from the primary estimate.")

def chat(b,p):
    b.start('Locked benchmarks   /   assistant replies',p.name+' at the turn boundary')
    b.para('Cells give <b>perplexity / BF16 agreement % / accuracy %</b> at identical reference histories. The counts in the headings refer to scored tokens. An asterisk marks the NVFP4 treatment selected in development.')
    b.head('Assistant content by source, then all conversation tokens')
    key='smoltalk' if '1.7B' in p.key else 'smol-smoltalk'
    columns(b,p,[('SmolTalk' if key=='smoltalk' else key,'domain/'+key,'main'),
                 ('UltraChat','domain/ultrachat_200k','main'),('Full chat','full','main')])
    b.note('The first two columns exclude template text and end markers. UltraChat supplies conversations outside the compression mixture. Full chat includes prompt and template tokens, with only the first unpredicted token per conversation omitted.')
    b.head('Reply starts and ends, then a separate plain-text diagnostic')
    columns(b,p,[('First token','first','main'),('End marker','end','main'),('Plain text','primary','prose')])
    b.note('The first token is the initial content token of each reference reply. The marker column asks whether a model predicts the end token when the reference ends. It cannot detect premature stops. The plain-text column uses the Base C4 and GitHub windows, without applying the chat template.')
    b.head('The end marker is a separate prediction')
    x=p.tok('bf16','end')
    y=p.tok('original','end')
    z=p.tok('3','end')
    change=p.effects('3','original','end')['accuracy_pp']
    b.para(f"On {x['n']:,} reference endings, BF16 predicted the marker {x['correct']:,} times, original NVFP4 {y['correct']:,} times and the selected 3-bit model {z['correct']:,} times. The 3-bit change against original NVFP4 was {interval(change)} percentage points, with a paired 95% interval by conversation.")
    q=p.effects('3','original')['accuracy_pp']
    b.para(f"The corresponding change on assistant content was {interval(q)} points. End markers are rare relative to content. A single average over a transcript can hide a large change in these decisions. We also evaluate termination on the models’ own replies.")

def diagnostics(b):
    for key in KEYS:
        p=Board(key)
        (chat if p.chat else base)(b,p)

