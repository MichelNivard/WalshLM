"""Verify each tile once for indexing. Subsequent fits read and hash only the requested rate."""
from pathlib import Path
import hashlib,json,sys
import torch
from safetensors.torch import load_file
from .queue import Run,read,sha,ident,atomic

def digest(data):return hashlib.sha256(data).hexdigest()

def position(rid):return Path('.local/selector-index')/(rid+'.json')

def build(run):
    meta=read(run.path/'complete.json')
    parts=[read(f) for f in sorted(run.path.glob('u-*.json'))]
    if ident(parts)!=meta['manifest']:raise ValueError('manifest')
    tiles=[]
    for i,p in enumerate(parts):
        if p['index']!=i or p['id']!=run.path.name:raise ValueError('tile sequence')
        path=run.path/f'u-{i:08d}.safetensors'
        data=path.read_bytes()
        if digest(data)!=p['sha256']:raise ValueError('tile integrity')
        start=8+int.from_bytes(data[:8],'little')
        fields=json.loads(data[8:start])
        values={}
        expected=[p['metrics']['groups'],run.cfg['keep']]
        if set(fields)!=set(run.cfg['modes']):raise ValueError('tile modes')
        for mode,field in fields.items():
            if field['dtype']!='I16' or field['shape']!=expected:raise ValueError('array')
            lo,hi=field['data_offsets']
            if hi-lo!=expected[0]*expected[1]*2 or lo<0 or start+hi>len(data):raise ValueError('bounds')
            values[mode]=[start+lo,hi-lo,digest(memoryview(data)[start+lo:start+hi])]
        tiles.append(values)
        if i%128==0:print(run.path.name,i,len(parts),flush=True)
    file=position(run.path.name)
    body=dict(id=run.path.name,manifest=meta['manifest'],tiles=tiles)
    if file.exists() and read(file)!=body:raise ValueError('different index')
    atomic(file,body)

class Reader:
    def __init__(self,rid,mode):
        run=Run(Path('.local/runs')/rid)
        self.path=run.path
        self.mode=mode
        self.cfg=run.cfg
        self.done=[read(f) for f in sorted(run.path.glob('u-*.json'))]
        self.index=read(position(rid))
        if (self.index['id']!=rid or self.index['manifest']!=ident(self.done)
            or self.index['manifest']!=read(run.path/'complete.json')['manifest']
            or len(self.index['tiles'])!=len(self.done) or mode not in self.cfg['modes']):
            raise ValueError('wrong index')
    def load(self,i):
        start,length,key=self.index['tiles'][i][self.mode]
        with open(self.path/f'u-{i:08d}.safetensors','rb',buffering=0) as f:
            f.seek(start)
            buf=bytearray(length)
            if f.readinto(buf)!=length or digest(buf)!=key:raise ValueError('bad selector slice')
        return {self.mode:torch.frombuffer(buf,dtype=torch.int16).reshape(self.done[i]['metrics']['groups'],self.cfg['keep'])}

def prepare(rid):
    run=Run(Path('.local/runs')/rid)
    if run.cfg['job']!='shortlist':raise ValueError('not a selector scan')
    build(run)
    out={}
    for mode in run.cfg['modes']:
        reader=Reader(rid,mode)
        indices=sorted(set([0,len(reader.done)//2,len(reader.done)-1]))
        for i in indices:
            if not torch.equal(reader.load(i)[mode],load_file(run.path/f'u-{i:08d}.safetensors')[mode]):
                raise ValueError('safetensors mismatch')
        out[mode]=indices
    name=run.cfg['checkpoint']
    atomic(Path('results')/('selector-index-'+name+'.json'),dict(id=rid,index=sha(position(rid)),checked=out,
           bytes_by_mode={m:sum(t[m][1] for t in reader.index['tiles']) for m in out},
           tiles=len(reader.done),source_manifest=reader.index['manifest']))

if __name__=='__main__':
    for rid in sys.argv[1:]:prepare(rid)

