"""Matched address census and timing definitions."""
from .typeset import Book,result,INK,BLUE,LEFT,RIGHT,RULE,WARM,LIGHT,CREAM,DIM
from .screens import reference

def overlap(b):
    b.start('Representation    /    Development data','Do the same groups need extra range?')
    b.para('We compared the positions assigned extra range in the Base and Instruct fits of each size. Each comparison uses 8,192 calibration tokens per stage and the same objective within each rate. We aligned the same named projection and 32-weight offset across independently encoded checkpoints. An independent reader extracted all scale extensions from the packed bytes and matched every per-matrix count in the fit logs.')
    b.formula('Overlap = groups marked in both / groups marked in either')
    b.note('Ignoring groups unmarked in both avoids a misleadingly high agreement from the many ordinary groups. The shaded portion shows the intersection as a fraction of the union. Equal counts require the same nonzero extension index in both fits. The underlying matrix gains may differ.')
    for size in ('135M','1.7B'):
        d=result('range-overlap-'+size)
        vals={k:x['total'] for k,x in d['counts'].items()}
        n=vals['w4-page']['groups']
        b.head(f'{size}    /    {n:,} aligned positions per layout')
        rows=[]
        for j,mode in enumerate(('w4','pair','w2')):
            for suffix,label in [('wide','wide'),('page','page')]:
                s=vals[mode+'-'+suffix]
                assert s['groups']==n and s['left']+s['right']==s['union']+s['intersection']
                rows.append([('4.5','3','2.5')[j]+'   '+label,*[f'{s[k]:,}' for k in ('left','right','intersection','same_extension')],
                             '',f"{100*s['jaccard']:.1f}%"])
        start=b.y
        widths=[78,64,69,66,61,113,55]
        b.table(['Bits','Base','Instruct','Both','Equal','Overlap','%'],rows,widths,height=18.5)
        for i,row in enumerate(rows):
            x=LEFT+sum(widths[:5])+8
            y=start+18.5*(i+1)+5
            w=widths[5]-14
            b.rect(x,y,w,8,LIGHT)
            b.rect(x,y,w*float(row[-1][:-1])/100,8,BLUE if i%2==0 else WARM)
        reference(b,size)
    b.para('At 4.5 bits on the larger model the wide layout used 645 of the same locations. Of these, 475 used the same extension. The dynamic page layout marked many more locations. Of its 12,221 shared locations, 12,049 used the same extension. The larger disagreement is about where to spend the bits.')
    b.note('Descriptive comparison only. The page encoder fixes the four-bit extensions using the weights before activation fitting. The wide encoder can change an extension when it changes the selector during fitting. This comparison therefore combines different sources of variation. We did not transfer a mask or selector between checkpoints.')

def protocol(b):
    b.start('Deployment    /    Measurement design','What counts as a faster response?')
    gpu=result('devices')
    assert all(c['arch']=='gfx1100' and c['vram']==21458059264 for c in gpu['cards'])
    b.para('The workstation has two Radeon RX 7900 XT cards. Each exposes 19.98 GiB to PyTorch. The two memory pools are separate. We used Pop!_OS 24.04, PyTorch 2.9.1 with ROCm 6.4 and Triton 3.5.1. We kept the operating system’s automatic power policy and left the desktop running.')
    b.head('Latency within a stream and throughput across streams')
    b.para('The first interval starts with already tokenized prompts on the host. It ends when the first generated IDs are available on the host. The subsequent intervals include the token transfers, generation loop and cache updates. PyTorch returns its top IDs through a blocking device copy. A private pipe carries the same requests and results for llama.cpp. Both paths use greedy decoding with BF16 key and value caches.')
    b.formula('Prefill = prompt tokens / seconds to first returned token')
    b.formula('Decode = tokens after first step / remaining seconds')
    b.para('A fresh process loads the model for each case. The filesystem cache remains uncontrolled. Load time excludes tokenization and covers model initialization, including placement. An untimed pair of warmups precedes seven timed responses. The primary tables give medians. Inter-token p95 uses all recorded intervals. The trials describe dispersion within one process and share the same loaded weights.')
    b.head('The same nine cases in three configurations')
    b.table(['Configuration','Cards','Copies','Batch per request','Requests at once'],
        [['Single','1','1','1 or 4','1'],['Replicas','2','2','1 or 4','2'],['Sharded','2','1','1 or 4','1']],
        [119,61,71,123,132],height=20,accent=[1])
    b.para('The fixed cases cross 32, 512, 2,048 and 4,096 input tokens with batch one or four. They always generate 128 steps. The ninth case uses a short completion or a two-turn chat at batch one and stops at the end marker or 128 tokens. Sharding splits the transformer blocks in half. The replicas start together. Their aggregate rate counts all generated tokens from the earliest start to the latest finish.')
    b.head('Memory and timing controls')
    b.para('A randomized permutation sets the order of methods within each configuration and workload. The controller checks low GPU activity, available memory and thermal headroom on both cards. Cooling pauses occur between trials. Kernel profiling runs separately.')
    b.note('Read-only Linux sensors sample VRAM, clock rates and temperatures about every 100 ms. Peak extra VRAM subtracts the pre-load reading on the same device. Host RSS sums the worker and any serving child. Sampling can miss transient peaks and shared mappings can be counted twice. The PyTorch allocator and GGML buffer logs provide separate checks.')

if __name__=='__main__':
    b=Book('.local/paper-draft/locations.pdf',True)
    overlap(b)
    protocol(b)
    b.finish()
