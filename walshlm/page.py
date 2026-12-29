"""Bulk page packing and portable reconstruction of variable group scales."""
import math,struct
import numpy as np
from . import variable,codec as c

MODES=tuple(k+'-page' for k in ('w4','pair','w2'))
WIDTH=np.array([variable.widths(k) for k in range(33)],dtype='i4')
OFF=np.where(np.arange(33)>0,33,1)[:,None]+np.cumsum(WIDTH,axis=1)-WIDTH

def pack(mode,scale,ids,codes,exponents):
    ids=np.asarray(ids,dtype='i4').reshape(-1,32)
    ext=np.asarray(exponents,dtype='i4').reshape(-1,32)
    if ids.shape!=ext.shape or np.any((ext<0)|(ext>16)):raise ValueError('exponents')
    marked=ext>0
    n=marked.sum(1)
    if np.any((ids<0)|(ids>=1<<WIDTH[n])):raise ValueError('selector')
    num=len(ids)
    head=np.zeros((num,67),dtype='u1')
    head[:,0]=(n>0)
    def insert(offset,values):
        i,j=np.divmod(offset,8)
        v=values.astype('u4')<<j.astype('u4')
        for k in range(3):
            np.bitwise_or.at(head,(np.arange(num)[:,None],i+k),(v>>(8*k)).astype('u1'))
    insert(np.broadcast_to(np.arange(32)[None,:]+1,ids.shape),marked)
    insert(OFF[n],ids)
    epos=512-4*(n[:,None]-marked.cumsum(1)+1)
    insert(epos,np.maximum(ext-1,0))
    blob=c.serialize(mode,scale,ids.flatten(),codes.reshape(num*32,-1))
    body=np.frombuffer(blob,'u1',offset=4).reshape(-1,c.BLOCK_BYTES[mode])[:,2:].reshape(num,-1)
    return blob[:4]+np.concatenate([head[:,:64],body],1).tobytes()

def parse(mode,blob):
    raw=np.frombuffer(blob,'u1',offset=4).reshape(-1,32*c.BLOCK_BYTES[mode])
    head=raw[:,:64].astype('u4')
    word=head[:,:62]+(head[:,1:63]<<8)+(head[:,2:64]<<16)
    word=np.pad(word,((0,0),(0,2)))
    word[:,-2]=head[:,-2]+(head[:,-1]<<8)
    word[:,-1]=head[:,-1]
    present=(head[:,0]&1)!=0
    bitmap=((word[:,0]>>1)|((word[:,3]&511)<<23))*present
    marked=(bitmap[:,None]>>np.arange(32,dtype='u4')[None,:])&1
    n=marked.sum(1).astype('i4')
    if not np.array_equal(n>0,present):raise ValueError('noncanonical bitmap')
    def pull(offset):
        i,j=np.divmod(offset,8)
        return word[np.arange(len(raw))[:,None],i]>>j
    ids=pull(OFF[n])&((1<<WIDTH[n])-1)
    epos=512-4*(n[:,None]-marked.cumsum(1,dtype='i4')+1)
    ex=((pull(epos)&15)+1)*marked
    return ids.astype('<u2'),ex.astype('u1'),raw[:,64:]

def decode(mode,blob,shape=None):
    ids,exp,body=parse(mode,blob)
    raw=np.concatenate([ids.reshape(-1,1).view('u1'),body.reshape(ids.size,-1)],1)
    w=c.decode(mode,blob[:4]+raw.tobytes())
    w*=np.exp2(exp.reshape(-1,1).astype('d')/3)
    if shape is None:return w
    n,d=shape
    if len(w)!=n*((d+31)//32):raise ValueError('dimensions')
    return w.reshape(n,-1)[:,:d].copy()
