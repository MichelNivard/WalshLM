"""Length-bounded binary interface to the pinned ggml harness."""
from pathlib import Path
import numpy as np
import subprocess,struct

class Worker:
    def __init__(self,bin,model,log,ngl=0,ctx=512,seqs=1,threads=3,verify=False):
        self.log=Path(log)
        self.ctx=ctx
        self.seqs=seqs
        self.pos=0
        with self.log.open('wb') as f:
            self.child=subprocess.Popen([str(Path(bin)/'walsh-worker'), str(model),str(ngl),str(ctx),
                    str(seqs),str(threads),str(int(verify))],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=f)
        self.vocab,self.load_time=struct.unpack('<id',self._read(12))
        if self.vocab!=49152:raise ValueError('check the vocabulary')
    def _read(self,n):
        out=self.child.stdout.read(n)
        if len(out)!=n: raise RuntimeError(f'worker failed {self.child.wait()} see {self.log}')
        return out
    def run(self,ids,reset=True,op=1):
        ids=np.asarray(ids,dtype='<i4')
        if ids.ndim==1:ids=ids[None,:]
        count,n=ids.shape
        if reset:self.pos=0
        if not (0<count<=self.seqs and n>0 and self.pos+n<=self.ctx and op in (0,1,2)):
            raise ValueError('invalid batch')
        if ids.min()<0 or ids.max()>=self.vocab:raise ValueError('invalid ID')
        self.child.stdin.write(struct.pack('<4i',int(reset),count,n,op)+ids.tobytes())
        self.child.stdin.flush()
        self.pos+=n
        if op==0:return np.frombuffer(self._read(count*4),'<i4')
        if op==2:n=1
        raw=np.frombuffer(self._read(4*count*n*self.vocab),'<f4')
        if not np.isfinite(raw).all():raise ValueError('nonfinite logits')
        if n>2048//count:
            chunks=[]
            start=0
            for i in range(0,n,2048//count):
                end=start+count*min(n-i,2048//count)*self.vocab
                chunks.append(raw[start:end].reshape(count,-1,self.vocab))
                start=end
            return np.concatenate(chunks,axis=1)
        return raw.reshape(count,n,self.vocab)
    def __enter__(self):return self
    def __exit__(self,kind,exc,tb):
        self.child.stdin.close()
        self.child.stdout.close()
        if self.child.wait() and kind is None:raise RuntimeError('worker crashed, see '+str(self.log))
