"""Variable group range allocation with independent, fixed-size pages of 32 groups."""
import numpy as np
from . import codec as c,wide

def widths(n):
    if n==0:return np.array([15]+[16]*31)
    if not 1<=n<=32:raise ValueError(n)
    q,r=divmod(479-4*n,32)
    return q+(np.arange(32)<r).astype(int)

def best(cost):
    # For each possible mask size assign the exact number of scale extensions.
    if cost.shape!=(32,2,17) or not np.isfinite(cost[:,:,10:]).all():raise ValueError('cost panel')
    best=None
    for n in range(33):
        b=widths(n)
        pos=np.arange(32)
        normal=cost[pos,0,b]
        expanded=cost[pos,1,b]
        mark=np.zeros(32,dtype=bool)
        mark[np.argsort(expanded-normal,kind='stable')[:n]]=True
        total=float(np.where(mark,expanded,normal).sum())
        if best is None or total<best[0]:best=total,mark,b
    return best

def write(mode,x,scale,ids,exp):
    if x.shape!=(32,32) or len(ids)!=32 or len(exp)!=32:raise ValueError('page')
    bits=0
    pos=0
    def push(v,n):
        nonlocal bits,pos
        v,n=int(v),int(n)
        if v<0 or v>=1<<n:raise ValueError('overflow')
        bits|=v<<pos
        pos+=n
    n=int(np.sum(exp>0))
    push(n>0,1)
    if n:
        for i in exp:push(i>0,1)
    for sid,b in zip(ids,widths(n),strict=True):push(sid,b)
    for e in exp:
        if e:push(e-1,4)
    if pos!=512:raise ValueError('offset')
    reduced=x.astype('d')/np.exp2(exp[:,None]/3.)
    codes=c.symbols(mode,reduced,ids,scale)
    blob=c.serialize(mode,scale,ids,codes)
    body=np.frombuffer(blob,'u1',offset=4).reshape(32,-1)[:,2:].copy().tobytes()
    return bits.to_bytes(64,'little')+body

def decode(mode,blob,scale):
    if len(blob)!=32*c.BLOCK_BYTES[mode]:raise ValueError('page size')
    head=int.from_bytes(blob[:64],'little')
    pos=0
    def take(n):
        nonlocal pos
        start=pos
        pos+=int(n)
        return (head>>start)&((1<<int(n))-1)
    present=take(1)
    bitmap=take(32) if present else 0
    if present and not bitmap:raise ValueError('noncanonical bitmap')
    counts=bitmap.bit_count()
    ids=np.array([take(b) for b in widths(counts)],dtype='<u2')
    exp=np.array([take(4)+1 if (bitmap>>i)&1 else 0 for i in range(32)])
    if pos!=512:raise ValueError('selector budget')
    body=np.frombuffer(blob,'u1',offset=64).reshape(32,-1)
    packed=np.concatenate([ids.view('u1').reshape(32,2),body],1)
    y=c.decode(mode,np.float32(scale).tobytes()+packed.tobytes())
    return y*np.exp2(exp[:,None]/3.),ids,exp

def error(z,step,mode):
    a=np.abs(z)
    v=a/step
    q=np.floor(v).clip(0,{'w4':7,'pair':2,'w2':1}[mode])
    if mode=='pair':
        p,r=np.split(q,2,axis=1)
        x,y=np.split(a,2,axis=1)
        both=(p==2)&(r==2)
        p[both&(x<=y)]=1
        r[both&(x>y)]=1
    diff=a-(q+.5)*step
    return np.einsum('ij,ij->i',diff,diff)

def compare(mode,x,scale):
    if x.shape!=(32,32):raise ValueError('page')
    ids=np.arange(65536)
    sign,step=c.signs_steps(mode,ids)
    raised=wide.spacings(mode)[wide.slots(ids)][:,None]*scale
    step=step*scale
    cost=np.zeros((32,2,17),'d')
    picks=np.zeros(cost.shape,'i')
    gain=np.rint(3*np.log2(np.maximum(1.,np.sqrt((x.astype('d')**2).mean(1))/scale))).clip(1,16).astype('i')
    wide_error=0.
    for j,row in enumerate(x):
        z=(sign*row.astype('d'))@c.H
        plain=error(z,step,mode)
        ext=error(z,step*np.exp2(gain[j]/3.),mode)
        at=wide.slots(ids)>15
        wide_error+=float(min(plain[~at].min(),error(z[at],raised[at],mode).min()))
        for v,sse in enumerate((plain,ext)):
            for b in range(10,17):
                k=sse[:1<<b].argmin()
                cost[j,v,b]=sse[k]
                picks[j,v,b]=k
    loss,mask,b=best(cost)
    chosen=picks[np.arange(32),mask.astype('i'),b]
    exponent=gain*mask
    blob=write(mode,x,scale,chosen,exponent)
    y,recovered,e=decode(mode,blob,scale)
    if not np.array_equal(recovered,chosen) or not np.array_equal(e,exponent):raise ValueError('round trip')
    true=float(np.square(x-y).sum())
    if not np.isclose(loss,true,rtol=1.e-7,atol=1.e-12):raise ValueError(('mismatch',loss,true))
    return dict(variable=true,wide=wide_error,uniform=float(cost[:,0,16].sum()),bytes=len(blob),
            marked=int(mask.sum()),selector_bits=int(b.sum()),flags=1+32*int(mask.any()),
            exponent_bits=int(mask.sum())*4,range_codes=exponent.tolist())
