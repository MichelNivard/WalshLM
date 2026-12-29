"""Wide-range Walsh. Trade only a subset of the largest spacing slot for an extended exponent."""
import math,struct
import numpy as np
from . import codec as c

MODES=('w4','pair','w2')
EXP=np.exp2(np.arange(13,dtype='d')/3.)

def spacings(mode):
    if mode not in MODES:raise ValueError(mode)
    return np.concatenate([c.STEPS[mode][:15],c.STEPS[mode][15]*EXP])

def slots(ids):
    left=ids>>8
    slot=(left+ids)&15
    return slot+(slot==15)*np.maximum(0,(left>>4)-3)

def signs_steps(mode,ids):
    ids=np.asarray(ids,dtype=np.int64).ravel()
    if not ((ids>=0)&(ids<65536)).all():raise ValueError('selector')
    signs=np.concatenate((c.MASK[0,ids>>8],c.MASK[1,ids&255]),axis=1)
    return signs,spacings(mode)[slots(ids),None]

def decode(mode,blob,shape=None):
    if mode not in MODES:raise ValueError(mode)
    raw=np.frombuffer(blob,'u1',offset=4).reshape(-1,c.BLOCK_BYTES[mode])
    ids=raw[:,0].astype('i')+256*raw[:,1].astype('i')
    y=c.decode(mode,blob)
    at=np.flatnonzero(slots(ids)>15)
    if len(at):
        # Use the same FP64 multiply order as the v1 CPU reference with the new spacing.
        scale=struct.unpack_from('<f',blob)[0]
        sign,step=signs_steps(mode,ids[at])
        q=c.unpack_bits(raw[at,2:],{'w4':4,'pair':5,'w2':2}[mode])
        if mode=='pair':
            v=q&7
            a,b=v//3+.5,v%3+.5
            z=np.concatenate((np.where(q&8,-a,a),np.where(q&16,-b,b)),axis=1)
        else:z=q-(7.5 if mode=='w4' else 1.5)
        if mode=='w4':y[at]=((z*(scale*step))@c.H)*sign
        else:y[at]=(z@c.W)*sign*(step*scale/math.sqrt(32.))
    if shape is None:return y
    n,d=shape
    if len(y)!=n*((d+31)//32):raise ValueError('shape differs from payload')
    return y.reshape(n,-1)[:,:d].copy()

def encode(mode,x,ids,scale):
    x=c.blocks(mode,x).astype('d')
    signs,step=signs_steps(mode,ids)
    z=(x*signs)@c.W
    v=z/(step*scale*math.sqrt(32.))
    if mode=='pair':
        a,b=np.split(np.abs(v),2,axis=-1)
        i,j=np.minimum(a,2).astype('u1'),np.minimum(b,2).astype('u1')
        corner=(i==2)&(j==2)
        i[corner&(a<=b)]=1
        j[corner&(a>b)]=1
        q=i*3+j+8*(z[:,:16]<0)+16*(z[:,16:]<0)
    else:
        bias=2 if mode=='w2' else 8
        q=np.clip(np.floor(v)+bias,0,2*bias-1).astype('u1')
    return c.serialize(mode,scale,ids,q)

def exhaustive(mode,x,scale):
    ids=np.arange(65536)
    sign,step=signs_steps(mode,ids)
    spacing=step*scale
    z=np.abs((sign*x.astype('d')[None,:])@c.H)
    i=np.floor(z/spacing)
    if mode=='pair':
        i=np.minimum(i,2)
        a,b=np.split(z,2,axis=-1)
        p,q=np.split(i,2,axis=-1)
        corner=(p==2)&(q==2)
        p[corner&(a<=b)]=1
        q[corner&(a>b)]=1
    else:i=np.minimum(i,7 if mode=='w4' else 1)
    return np.square(z-(i+.5)*spacing).sum(1)
