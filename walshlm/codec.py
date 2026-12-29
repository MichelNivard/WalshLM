"""Portable projection codecs. A single little-endian FP32 scale precedes row-major blocks."""
from functools import lru_cache
import itertools, math, struct
import numpy as np

BLOCK_BYTES={'w4':18,'pair':12,'w2':10,'d4':10,'d4x':10,'nv':9}
GROUP={key:16 if key=='nv' else 32 for key in BLOCK_BYTES}
W=np.array([[(-1)**((i&j).bit_count()) for j in range(32)] for i in range(32)],'d')
H=W/math.sqrt(32)
MASK=np.random.Generator(np.random.PCG64(48519)).integers(0,2,(2,256,16))*2-1
STEPS={
 'w4':np.array([.129,.15,.166,.178,.192,.204,.218,.231,.244,.261,.281,.306,.345,.42,.6,1.2]),
 'pair':np.array([.363,.456,.519,.574,.589,.636,.669,.705,.741,.761,.800,.910,.933,1.268,1.477,2.462]),
 'w2':np.array([.32,.42,.5,.56,.63,.70,.78,.85,.92,1.,1.1,1.24,1.4,1.65,2.1,3.2]),
}
STEPS['d4']=STEPS['w2']*.625
STEPS['d4x']=STEPS['w2']*.5
F4=np.array([0,.5,1,1.5,2,3,4,6],np.float32)
codes=np.arange(127)
F8=np.ldexp((codes&7)/8.+((codes>>3)!=0),np.maximum(codes>>3,1)-7).astype('f')

def bf16(x):
    u=np.ascontiguousarray(x,dtype='<f4').view('<u4')
    return ((u+32767+((u>>16)&1))>>16).astype('<u2')

def as_float(bits):
    return (np.asarray(bits,dtype='<u4')<<16).view('<f4')

def pack_bits(values,bits):
    vals=np.asarray(values)
    if vals.ndim!=2 or vals.shape[1]*bits%8 or np.any(vals<0) or np.any(vals>=1<<bits):
        raise ValueError('symbol or group length out of range')
    buf=np.zeros((len(vals),vals.shape[1]*bits//8+1),'u1')
    for j in range(vals.shape[1]):
        k,r=divmod(j*bits,8)
        q=vals[:,j].astype(np.uint16)<<r
        buf[:,k]|=q.astype('u1')
        buf[:,k+1]|=(q>>8).astype('u1')
    return buf[:,:-1].copy()

def unpack_bits(body,bits):
    w=np.pad(body.astype('u2'),((0,0),(0,1)))
    offset=np.arange(body.shape[1]*8//bits)*bits
    j=offset//8
    return ((w[:,j]+256*w[:,j+1])>>(offset%8))&((1<<bits)-1)

def round_even(x,levels):
    edges=(levels[1:]+levels[:-1])*np.float32(.5)
    i=np.searchsorted(edges,x,side='left')
    tie=x==edges[np.minimum(i,len(edges)-1)]
    return (i+((i%2==1)&tie)).astype('u1')

def nv_codes(x,scale,idx=None):
    v=np.asarray(x,'f').reshape(-1,16)
    if idx is None: idx=round_even((abs(v).max(1)/np.float32(6))/np.float32(scale),F8)
    idx=np.asarray(idx).reshape(-1)
    if len(idx)!=len(v) or np.any(idx>126) or np.any(idx<0): raise ValueError('NV scale')
    s=F8[idx]*np.float32(scale)
    norm=np.divide(abs(v),s[:,None],out=np.zeros_like(v),where=s[:,None]!=0)
    return idx,round_even(norm,F4) | (np.signbit(v).astype('u1')<<3)

def signs_steps(mode,ids):
    ids=np.asarray(ids,dtype=np.int64).ravel()
    if np.any(ids<0) or np.any(ids>=(256 if mode=='d4x' else 65536)): raise ValueError('selector')
    l,r=ids>>8,ids&255
    if mode=='d4x': l=(157*r+53)&255
    signs=np.concatenate((MASK[0,l],MASK[1,r]),axis=1)
    slot=r&15 if mode=='d4x' else (l+r)&15
    return signs,STEPS[mode][slot,None]

@lru_cache(maxsize=2)
def lattice(n):
    # Fixed inversion-symmetric D4 subset. Pair each chosen point with its negative.
    if n not in (256,512): raise ValueError(n)
    v=[p for p in itertools.product(range(-5,6),repeat=4)
       if sum(p)%2==0 and next((a for a in p if a),0)>0]
    v.sort(key=lambda p:(sum(x*x for x in p),p))
    a=np.array(v[:n//2],float)
    return np.concatenate([a,-a])

def symbols(mode,x,ids,scale):
    signs,step=signs_steps(mode,ids)
    z=(x*signs)@W
    scaled=z/(scale*math.sqrt(32)*step)
    if mode=='w4':
        # Reproduce the original float64 summation on the pilot encoder.
        return np.clip(np.floor(((x/scale)*signs)@H/step)+8,0,15).astype('u1')
    if mode=='w2': return np.clip(np.floor(scaled)+2,0,3).astype('u1')
    if mode=='pair':
        a,b=np.split(abs(scaled),2,axis=-1)
        i,j=np.minimum(a,2).astype('u1'),np.minimum(b,2).astype('u1')
        both=(i==2)&(j==2)
        i[both&(a<=b)]=1
        j[both&(a>b)]=1
        return i*3+j+8*(z[:,:16]<0)+16*(z[:,16:]<0)
    book=lattice(256 if mode=='d4' else 512)
    v=scaled.reshape(-1,4)
    nn=np.empty(len(v),'u2')
    for start in range(0,len(v),2048):
        chunk=v[start:start+2048]
        nn[start:start+len(chunk)]=np.argmin((book**2).sum(1)-2*chunk@book.T,axis=1)
    return nn.reshape(-1,8)

def serialize(mode,scale,ids,q):
    if not np.isfinite(scale) or scale<=0: raise ValueError('invalid multiplier')
    headbytes=1 if mode in ('nv','d4x') else 2
    idx=np.asarray(ids).ravel()
    if np.any(idx<0) or np.any(idx>(126 if mode=='nv' else 2**(8*headbytes)-1)): raise ValueError('id overflow')
    head=idx.astype('<u'+str(headbytes)).view('u1').reshape(-1,headbytes)
    bits={'nv':4,'w4':4,'w2':2,'pair':5,'d4':8,'d4x':9}[mode]
    buf=np.concatenate((head,pack_bits(q,bits)),axis=1)
    if buf.shape[1]!=BLOCK_BYTES[mode]: raise ValueError('invalid width')
    return struct.pack('<f',scale)+buf.tobytes()

def blocks(mode,w):
    if w.ndim!=2 or not np.isfinite(w).all(): raise ValueError('finite matrices only')
    g=GROUP[mode]
    return np.pad(w,((0,0),(0,-w.shape[1]%g))).reshape(-1,g)

def encode(mode,w,ids=None,scale=None):
    w=np.asarray(w,dtype='f')
    x=blocks(mode,w)
    if scale is None:
        scale=abs(x).max()/(448.*6.) if mode=='nv' else np.sqrt((w.astype('d')**2).mean())
        scale=scale or 1.
    scale=np.float32(scale)
    if mode=='nv': ids,q=nv_codes(x,scale,ids)
    else:
        if ids is None: raise ValueError('Walsh encoding requires explicit selectors')
        q=symbols(mode,x.astype('d'),ids,float(scale))
    return serialize(mode,scale,ids,q)

def decode(mode,blob,shape=None):
    scale=struct.unpack_from('<f',blob)[0]
    if not math.isfinite(scale) or scale<=0: raise ValueError('invalid multiplier')
    raw=np.frombuffer(blob,'u1',offset=4).reshape(-1,BLOCK_BYTES[mode])
    if mode=='nv':
        if np.any(raw[:,0]>126): raise ValueError('invalid NV scale')
        q=unpack_bits(raw[:,1:],4)
        y=F4[q&7]*(F8[raw[:,0]]*np.float32(scale))[:,None]
        y=np.where(q&8,-y,y)
    else:
        off=1 if mode=='d4x' else 2
        ids=raw[:,0].astype(int)
        if off==2: ids+=raw[:,1].astype(int)*256
        sign,step=signs_steps(mode,ids)
        q=unpack_bits(raw[:,off:],{'w4':4,'pair':5,'w2':2,'d4':8,'d4x':9}[mode])
        if mode=='pair':
            v=q&7
            a,b=v//3+.5,v%3+.5
            z=np.concatenate((np.where(q&8,-a,a),np.where(q&16,-b,b)),axis=1)
        elif mode.startswith('d4'): z=lattice(256 if mode=='d4' else 512)[q].reshape(-1,32)
        else: z=q-(7.5 if mode=='w4' else 1.5)
        if mode=='w4': y=((z*(scale*step))@H)*sign
        else: y=(z@W)*sign*(step*scale/math.sqrt(32))
    if shape is None: return y
    rows,cols=shape
    g=GROUP[mode]
    if len(y)!=rows*((cols+g-1)//g): raise ValueError('shape differs from payload')
    return y.reshape(rows,-1)[:,:cols].copy()
