"""Experimental ROCm packed linear. Unpack each tile in registers, accumulate in FP32."""
import math, struct
import numpy as np
import torch
from torch import nn
from . import codec,wide,page,loader
try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as e:
    if e.name!='triton':raise
    triton=None

if triton is not None:
    @triton.jit
    def _fwht(z,R:tl.constexpr):
        # A butterfly on the fastest axis, then rotate the five bit positions.
        for _ in tl.static_range(5):
            a,b=tl.split(tl.reshape(z,(R,16,2)))
            joined=tl.join(a+b,a-b)
            z=tl.reshape(tl.permute(joined,(0,2,1)),(R,32))
        return z

    @triton.jit
    def _ones(v):
        v=v.to(tl.uint32)
        v=v-((v>>1)&0x55555555)
        v=(v&0x33333333)+((v>>2)&0x33333333)
        v=(v+(v>>4))&0x0f0f0f0f
        return (((v*0x01010101).to(tl.uint32))>>24).to(tl.int32)

    @triton.jit
    def _header(P,off,valid,W:tl.constexpr):
        group=off//W
        start=(group//32)*(32*W)
        j=group&31
        flag=tl.load(P+start,valid,0).to(tl.uint32)
        bits=(flag>>1)
        for k in tl.static_range(1,5):
            bits=bits|(tl.load(P+start+k,valid,0).to(tl.uint32)<<(8*k-1))
        bits=tl.where((flag&1)!=0,bits,0).to(tl.uint32)
        n=_ones(bits)
        r=479-4*n
        width=tl.where(n>0,(r>>5)+(j<(r&31)).to(tl.int32),16-(j==0).to(tl.int32))
        pos=tl.where(n>0,33+j*(r>>5)+tl.minimum(j,r&31),tl.maximum(1,j*16))
        addr=start+pos//8
        # The third byte may be the first coefficient byte, masked off below.
        q=tl.load(P+addr,valid,0).to(tl.int32)
        q=q|(tl.load(P+addr+1,valid,0).to(tl.int32)<<8)
        q=q|(tl.load(P+addr+2,valid,0).to(tl.int32)<<16)
        sel=(q>>(pos&7))&((1<<width)-1)
        before=_ones(bits&((j.to(tl.uint32)*0+1<<j)-1))
        epos=512-4*(n-before)
        mark=((bits>>j)&1)!=0
        exponent=tl.load(P+start+epos//8,valid&mark,0).to(tl.int32)
        e=tl.where(mark,((exponent>>(epos&7))&15)+1,0)
        return sel&255,sel>>8,e,start+64+j*(W-2)-2

    @triton.jit
    def _block(P,Scale,Mask,Book,off,valid,MODE:tl.constexpr,R:tl.constexpr):
        k=tl.arange(0,32)
        if MODE==0:
            # two adjacent 9-byte NVFP4 blocks in one tile
            addr=off[:,None]+(k[None,:]//16)*9
            s=tl.load(P+addr,valid[:,None],0).to(tl.int32)
            q=(tl.load(P+addr+1+(k[None,:]%16)//2,valid[:,None],0).to(tl.int32)>>((k[None,:]&1)*4))&15
            f=tl.load(Book+(q&7))*tl.load(Scale+s)
            return tl.where((q&8)==0,f,-f).to(tl.bfloat16)
        else:
            BASE:tl.constexpr=MODE-9 if MODE>=10 else (MODE-6 if MODE>=7 else MODE)
            if MODE>=10:
                W:tl.constexpr=18 if BASE==1 else (12 if BASE==2 else 10)
                lo,hi,e,off=_header(P,off,valid,W)
                slot=((hi+lo)&15)+e*16
            else:
                lo=tl.load(P+off,valid,0).to(tl.int32)
                if MODE==5:
                    hi=(lo*157+53)&255
                    slot=lo&15
                else:
                    hi=tl.load(P+off+1,valid,0).to(tl.int32)
                    slot=(hi+lo)&15
                    if MODE>=7:
                        slot+=tl.where(slot==15,tl.maximum(0,(hi>>4)-3),0)
            m=tl.where(k[None,:]<16,hi[:,None],lo[:,None]+256)
            sign=tl.load(Mask+m*16+(k[None,:]&15)).to(tl.float32)
            if BASE==1:
                val=tl.load(P+off[:,None]+2+k[None,:]//2,valid[:,None],0).to(tl.int32)
                z=((val>>((k[None,:]&1)*4))&15).to(tl.float32)-7.5
            elif BASE==2:
                bit=(k&15)*5
                addr=off[:,None]+2+bit[None,:]//8
                low=tl.load(P+addr,valid[:,None],0).to(tl.int32)
                high=tl.load(P+addr+1,valid[:,None]&(bit[None,:]//8<9),0).to(tl.int32)
                q=((low+(high<<8))>>(bit[None,:]%8))&31
                f=tl.where(k[None,:]<16,(q&7)//3,(q&7)%3).to(tl.float32)+.5
                z=tl.where((q&tl.where(k[None,:]<16,8,16))==0,f,-f)
            elif BASE==3:
                val=tl.load(P+off[:,None]+2+k[None,:]//4,valid[:,None],0).to(tl.int32)
                z=((val>>((k[None,:]&3)*2))&3).to(tl.float32)-1.5
            else:
                if MODE==4:
                    q=tl.load(P+off[:,None]+2+k[None,:]//4,valid[:,None],0).to(tl.int32)
                else:
                    bit=k//4*9
                    addr=off[:,None]+1+bit[None,:]//8
                    low=tl.load(P+addr,valid[:,None],0).to(tl.int32)
                    high=tl.load(P+addr+1,valid[:,None],0).to(tl.int32)
                    q=((low+(high<<8))>>(bit[None,:]%8))&511
                z=tl.load(Book+q*4+(k[None,:]&3))
            coeff=_fwht(z,R)*sign
            gain=tl.load(Scale+slot)
            return (coeff.to(tl.float64)*gain[:,None]).to(tl.float32).to(tl.bfloat16)

    @triton.jit
    def _linear(X,P,Scale,Mask,Book,Y,M,N:tl.constexpr,K:tl.constexpr,
                MODE:tl.constexpr,WIDTH:tl.constexpr,BM:tl.constexpr,BN:tl.constexpr,BG:tl.constexpr):
        m=tl.program_id(0)*BM+tl.arange(0,BM)
        n=tl.program_id(1)*BN+tl.arange(0,BN)
        r=tl.arange(0,BN*BG)
        row=tl.program_id(1)*BN+r//BG
        acc=tl.full((BM,BN),0.,tl.float32)
        groups:tl.constexpr=(K+31)//32
        for it in range((groups+BG-1)//BG):
            g=it*BG+(r%BG)
            off=(row*groups+g)*WIDTH
            k=it*BG*32+tl.arange(0,BG*32)
            if MODE==6:
                # Explicit diagnostic control. No compressed representation here.
                w=tl.load(P+n[:,None]*K+k[None,:],(n[:,None]<N)&(k[None,:]<K),0.)
            else:
                w=_block(P,Scale,Mask,Book,off,(row<N)&(g<groups),MODE,BN*BG)
                w=tl.reshape(w,(BN,BG*32))
            x=tl.load(X+m[:,None]*K+k[None,:],(m[:,None]<M)&(k[None,:]<K),0.)
            if BM==1:
                acc+=tl.sum(w.to(tl.float32)*x.to(tl.float32),axis=1)[None,:]
            else:
                acc=tl.dot(x,tl.trans(w),acc)
        tl.store(Y+m[:,None]*N+n[None,:],acc,(m[:,None]<M)&(n[None,:]<N))

class PackedLinear(nn.Module):
    """Use CPU decoding only on CPU. GPU errors propagate without hidden fallbacks."""
    def __init__(self,mode,blob,shape,version=1):
        super().__init__()
        self.mode=mode
        if version not in (0,1,2,3):raise ValueError('kernel version')
        self.version=version
        self.out_features,self.in_features=shape
        tags=('nv','w4','pair','w2','d4','d4x',None)+loader.RANGED
        self.tag=tags.index(mode)
        base=mode.split('-')[0]
        self.width=codec.BLOCK_BYTES[base]*(2 if mode=='nv' else 1)
        if mode=='nv' and self.in_features%32>0 and self.in_features%32<=16:
            r=np.frombuffer(blob,'u1',offset=4).reshape(shape[0],-1)
            blob=blob[:4]+np.pad(r,((0,0),(0,9))).tobytes()
        if len(blob)!=4+self.out_features*math.ceil(self.in_features/32)*self.width:
            raise ValueError('bad payload size')
        scale=struct.unpack_from('<f',blob)[0]
        if not math.isfinite(scale) or scale<=0: raise ValueError('invalid scale')
        raw=np.frombuffer(blob,'u1',offset=4).copy()
        if mode=='nv' and np.any(raw[::9]>126): raise ValueError('bad index')
        self.register_buffer('payload',torch.from_numpy(raw))
        self.register_buffer('gain',torch.tensor(scale,dtype=torch.float32))
        if mode in page.MODES:
            if len(raw)%(32*self.width):raise ValueError('incomplete page')
            exponent=np.exp2(np.arange(17,dtype='d')/3.)
            scales=(exponent[:,None]*codec.STEPS[base][None,:]).flatten()*scale/math.sqrt(32)
        elif mode.endswith('-wide'):scales=wide.spacings(base)*scale/math.sqrt(32)
        else:scales=codec.F8*scale if mode=='nv' else codec.STEPS[mode]*scale/math.sqrt(32)
        book=codec.lattice(256 if mode=='d4' else 512) if mode in ('d4','d4x') else codec.F4
        self.register_buffer('steps',torch.tensor(scales,dtype=torch.float32 if mode=='nv' else torch.float64),persistent=False)
        self.register_buffer('mask',torch.tensor(codec.MASK,dtype=torch.int8),persistent=False)
        self.register_buffer('book',torch.tensor(book,dtype=torch.float32),persistent=False)
    @property
    def backend(self):
        return 'triton' if self.payload.is_cuda else 'cpu-reference'
    def forward(self,x):
        k=self.in_features
        if x.shape[-1]!=k or x.dtype!=torch.bfloat16 or x.device!=self.payload.device:
            raise ValueError('expected colocated BF16 inputs')
        if not x.is_cuda:
            b=struct.pack('<f',self.gain.item())+self.payload.numpy().tobytes()
            w=loader.decode(self.mode,b).reshape(self.out_features,-1)[:,:k]
            return torch.nn.functional.linear(x,torch.tensor(w,dtype=torch.bfloat16))
        if triton is None:raise RuntimeError('the GPU backend requires Triton')
        if self.steps.dtype!=(torch.float32 if self.mode=='nv' else torch.float64): raise ValueError('step precision changed')
        m=x.numel()//k
        n=self.out_features
        out=torch.empty((*x.shape[:-1],n),device=x.device,dtype=x.dtype)
        if not m: return out
        warps=4
        if self.version==3:
            from .tiles import TILES
            # Shapes with no successful alternative retain the v2 implementation.
            bm,bn,bg,warps=TILES.get((self.mode,n,k,min(m,128)),(16,16,4,4))
        else:
            bm=1 if m==1 and self.version!=2 else 16
            bn,bg=(16,1) if self.version==0 else ((4,16) if bm==1 else (16,4))
        with torch.cuda.device(x.device):
            _linear[(triton.cdiv(m,bm),triton.cdiv(n,bn))](
                x.contiguous(),self.payload,self.steps,self.mask,self.book,out,m,n,k,
                self.tag,self.width,bm,bn,bg,num_warps=warps)
        return out
