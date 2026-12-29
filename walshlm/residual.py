"""Two-stage scalar ablation. One fixed-size sign field for each pair or quartet."""
import struct
import numpy as np
from . import codec as c

def params(bits,ids):
    ids=np.asarray(ids,dtype=np.int64)
    if bits not in (8,16) or np.any((ids<0)|(ids>=1<<bits)):raise ValueError('selector')
    r=ids&255
    l=(r*157+53)&255 if bits==8 else ids>>8
    slot=(r if bits==8 else l+r)&15
    signs=np.concatenate((c.MASK[0,l],c.MASK[1,r]),axis=-1)
    return signs,c.STEPS['w2'][slot,None]

def codes(target,d,correction):
    if not correction:
        q=np.clip(np.floor(target)+2,0,3)
        return q-1.5,q,np.empty((*q.shape[:-1],0),dtype='u1')
    shape=(*target.shape[:-1],32//d,d)
    z=target.reshape(shape)
    def option(shift):
        q=np.clip(np.floor(z-shift)+2,0,3)
        value=q-1.5+shift
        return np.square(value-z).sum(-1),q,value
    a,low,y=option(-.25)
    b,high,x=option(.25)
    positive=b<a
    def merge(l,h):return np.where(positive[...,None],h,l).reshape(target.shape)
    return merge(y,x),merge(low,high),positive

def encode(bits,w,ids,scale,correction=True):
    scale=np.float32(scale)
    if not np.isfinite(scale) or scale<=0:raise ValueError('matrix scale')
    x=c.blocks('w2',w).astype('d')
    ids=np.asarray(ids).reshape(len(x),-1)
    chunk=[]
    for i in range(0,len(ids),32):
        v=x[i:i+32]
        cid=ids[i:i+32]
        signs,s=params(bits,cid)
        step=scale*s
        target=((v[:,None,:]*signs)@c.H)/step
        y,q,r=codes(target,32//bits,correction)
        error=np.square((y-target)*step).sum(-1)
        ix=(np.arange(len(v)),error.argmin(1))
        head=cid[ix].astype('<u'+str(bits//8)).view('u1').reshape(len(v),-1)
        body=[head,c.pack_bits(q[ix],2)]
        if correction:body.append(c.pack_bits(r[ix],1))
        chunk.append(np.concatenate(body,axis=1))
    return struct.pack('<f',scale)+np.concatenate(chunk,axis=0).tobytes()

def decode(bits,blob,shape,correction=True):
    if bits not in (8,16):raise ValueError('selector width')
    scale=struct.unpack_from('<f',blob)[0]
    if not np.isfinite(scale) or scale<=0:raise ValueError('scale')
    n,k=shape
    width=bits//8
    row=8+width*(1+int(correction))
    raw=np.frombuffer(blob,'u1',offset=4).reshape(n*((k+31)//32),row)
    ids=raw[:,:width].copy().view('<u'+str(width)).reshape(-1)
    signs,s=params(bits,ids)
    z=c.unpack_bits(raw[:,width:width+8],2)-1.5
    if correction:
        sign=c.unpack_bits(raw[:,width+8:],1)*.5-.25
        z+=np.repeat(sign,32//bits,axis=1)
    y=(z@c.H)*signs*(scale*s)
    return y.reshape(n,-1)[:,:k].copy()
