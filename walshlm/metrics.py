"""Score common prefixes with a fixed teacher. Aggregate by independent item."""
import math
import numpy as np
import torch

def score(logits,teacher,ids,mask):
    if logits.ndim!=2 or len(ids)!=len(logits) or len(mask)!=len(ids):
        raise ValueError('one row per token including last')
    chosen=mask[1:].bool()
    pred=logits[:-1][chosen].float()
    ref=teacher[:-1][chosen].float()
    truth=ids[1:][chosen]
    if not len(pred): return np.zeros(4,dtype=np.float64)
    ll=pred.log_softmax(-1)
    nll=-ll.gather(1,truth[:,None]).double().sum()
    top=pred.argmax(-1)
    if not torch.isfinite(nll): raise ValueError('nonfinite logits')
    return np.array([len(truth),float(nll),int((top==ref.argmax(-1)).sum()),int((top==truth).sum())],dtype=np.float64)

def summarize(rows):
    n,cost,agree,correct=np.asarray(rows,dtype='d').reshape(-1,4).sum(0)
    if n<=0: raise ValueError('empty sample')
    return dict(n=int(n),nll=cost/n,perplexity=math.exp(cost/n),matches=int(agree),agreement_pct=100*agree/n,
                correct=int(correct),accuracy_pct=100*correct/n)

def contrast(a,b):
    x=a[...,1:]/a[...,:1]-b[...,1:]/b[...,:1]
    x[...,0]=np.expm1(x[...,0])
    return x*100

def paired(a,b,groups,draws=20000,seed=20261229):
    # Rows are sums over all turns and windows for one document or conversation.
    a,b=np.asarray(a,'d'),np.asarray(b,'d')
    groups=np.asarray(groups)
    if a.shape!=b.shape or a.shape!=(len(groups),4) or not np.array_equal(a[:,0],b[:,0]) or (a[:,0]<=0).any():
        raise ValueError('unpaired counts')
    rng=np.random.default_rng(seed)
    pools=[np.flatnonzero(groups==v) for v in np.unique(groups)]
    stats=np.empty((draws,3))
    step=min(512,max(1,2**18//len(groups)))
    for i in range(0,draws,step):
        n=min(step,draws-i)
        ix=np.concatenate([rng.choice(p,(n,len(p))) for p in pools],1)
        stats[i:i+n]=contrast(a[ix].sum(1),b[ix].sum(1))
    return dict(columns=['ppl_change_pct','agreement_pp','accuracy_pp'],draws=draws,
                estimate=contrast(a.sum(0),b.sum(0)).tolist(),interval=np.quantile(stats,[.025,.975],axis=0).T.tolist())
