"""Explicit, single-commit model publication with per-repository recovery and ownership checks."""
from pathlib import Path
import sys,hashlib,subprocess,re,os,fcntl
from huggingface_hub import HfApi,CommitOperationAdd
from walshlm.queue import read,sha,ident,atomic
from evaluation.freeze import gate,RATES,FROZEN,committed
from .prepare import OWNER,repo,directory,privacy,LARGE,prepare,title

HUB='https://huggingface.co'
COLLECTION='SmolLM2 1.7B with WalshLM'
LEDGER=Path('results/releases')
LOCAL=Path('.local/publication')
ALL=[(key,r) for key in LARGE for r in RATES]

def login(api):
    if api.endpoint!=HUB:raise ValueError('unexpected host')
    me=api.whoami()
    if me['name']!=OWNER or me['type']!='user':raise PermissionError('account mismatch')

def own(m,name):
    if m.id!=name or name.split('/')[0]!=OWNER or m.private or m.gated:
        raise ValueError('wrong model, privacy or owner')
    if m.author is not None and m.author!=OWNER:raise ValueError('unexpected author')

def manifest(folder,names):
    files={}
    for name in names:
        f=folder/name
        n=f.stat().st_size
        git=hashlib.sha1(b'blob '+str(n).encode()+b'\0'+f.read_bytes()).hexdigest() if n<16*2**20 else None
        files[name]=dict(bytes=n,sha256=sha(f),git=git)
    return files

def match(m,name,files):
    own(m,name)
    server={f.rfilename:f for f in m.siblings if f.rfilename!='.gitattributes'}
    if set(server)!=set(files):raise ValueError('unexpected file list')
    for key,row in files.items():
        remote=server[key]
        if remote.size!=row['bytes']:raise ValueError('size mismatch '+key)
        if remote.lfs:
            if remote.lfs.sha256!=row['sha256']:raise ValueError('large-file hash mismatch '+key)
        elif not row['git'] or remote.blob_id!=row['git']:raise ValueError('blob hash mismatch '+key)
    if not re.fullmatch('[a-f0-9]{40}',m.sha):raise ValueError('unversioned upload')
    return m.sha

def verify_loader(revision):
    """Pin every source file that determines binary layout, inference or offline verification."""
    if not re.fullmatch('[a-f0-9]{40}',revision):raise ValueError('loader pin')
    names=['pyproject.toml','configs/rocm.lock','release/verify.py','runtime/client.py','runtime/worker.cpp',
        'runtime/latency.py','runtime/qualification.py','runtime/build.sh','runtime/adapt.py','runtime/walsh-hip.h',
        'runtime/walsh-cpu.h','runtime/enable.py','runtime/tile.h','runtime/decode.h','runtime/choices.h',
        'runtime/probe.hip','runtime/tuning.py','results/kernel-choices.json',
        *['walshlm/'+f+'.py' for f in ('packed','loader','model','codec','page','wide','variable','tiles',
                                         'run','chat','metrics','queue')]]
    return check_files(revision,names)

def check_files(revision,names):
    pinned={}
    for name in names:
        data=subprocess.check_output(['git','show',revision+':'+name])
        if data!=Path(name).read_bytes():raise ValueError('pinned code has changed '+name)
        pinned[name]=hashlib.sha256(data).hexdigest()
    return ident(pinned)

def evidence(key,r):
    folder=directory(key,r)
    meta=read(folder/'walshlm.json')['provenance']
    _,entry,freeze=gate(key,r)
    if (meta['draft'] or meta['repository']!=repo(key,r) or meta['run']!=entry['run']
        or meta['key']!=key or meta['rate']!=r):raise ValueError('release provenance')
    prepare(key,r,meta['loader'])
    committed(FROZEN)
    loader_hash=verify_loader(meta['loader'])
    for label in ('bf16','original','matched','strongest',*RATES):
        for what in ('quality/'+key+'/decoded/main/'+label+'.json','core/'+key+'/'+label+'/all.json'):
            f=Path('results')/what
            if read(f)['spec']['freeze']!=freeze:raise ValueError('stale benchmark')
        if key.endswith('Instruct'):
            for test in ('behavior','mt','rewrite'):
                f=Path('results/chat')/key/label/(test+'-greedy.json')
                if read(f)['spec']['freeze']!=freeze:raise ValueError('stale generated benchmark')
    proof={}
    for backend in ('triton','ggml-hip','decoded','ggml-cpu'):
        f=Path('results/local-reload')/title(key,r)/(backend+'.json')
        row=read(f)
        if (row['key']!=key or row['backend']!=backend or row['checksums']!=sha(folder/'SHA256SUMS')
            or row['script']!=sha('release/verify.py') or len(row['cases'])!=6 or not row['generated']
            or row['total']['n']<=0):raise ValueError('need local offline evidence')
        proof[backend]=sha(f)
    return dict(name=repo(key,r),key=key,rate=r,loader=meta['loader'],freeze=freeze,
                local=proof,loader_hash=loader_hash,files=manifest(folder,privacy(folder)))

def publication(api,key,r,record):
    name=repo(key,r)
    if record['name']!=name:raise ValueError('identity')
    login(api)
    state=LOCAL/(title(key,r)+'.json')
    receipt=LEDGER/(title(key,r)+'.json')
    if receipt.exists():
        public=read(receipt)
        if public['manifest']!=record:raise ValueError('previous receipt does not match')
        revision=public['revision']
        remote=api.model_info(name,revision=revision,files_metadata=True)
        if match(remote,name,record['files'])!=revision:raise ValueError('revision mismatch')
        return
    if not state.exists():
        if api.repo_exists(name,repo_type='model'):raise FileExistsError(name)
        created=api.create_repo(name,repo_type='model',private=False,exist_ok=False)
        if created.repo_id!=name:raise ValueError('unexpected creation response')
        atomic(state,dict(repo=name,record=ident(record)))
    if read(state)!=dict(repo=name,record=ident(record)):raise ValueError('local creation record')
    current=api.model_info(name,files_metadata=True)
    own(current,name)
    if not any(f.rfilename!='.gitattributes' for f in current.siblings):
        folder=directory(key,r)
        if manifest(folder,privacy(folder))!=record['files']:raise ValueError('package changed')
        operations=[CommitOperationAdd(path_in_repo=f,path_or_fileobj=folder/f) for f in sorted(record['files'])]
        login(api)
        result=api.create_commit(name,repo_type='model',operations=operations,num_threads=2,
             commit_message='Release '+title(key,r),parent_commit=current.sha)
        current=api.model_info(name,revision=result.oid,files_metadata=True)
        if current.sha!=result.oid:raise ValueError('receipt mismatch')
    revision=match(current,name,record['files'])
    public=HfApi(endpoint=HUB,token=False).model_info(name,revision=revision,files_metadata=True)
    if match(public,name,record['files'])!=revision:raise ValueError('anonymous metadata')
    atomic(receipt,dict(manifest=record,revision=revision,url=HUB+'/'+name+'/tree/'+revision))
    print('verified public revision',name,revision,flush=True)

def collection(api):
    names={repo(k,r) for k,r in ALL}
    for key,r in ALL:
        item=read(LEDGER/(title(key,r)+'.json'))
        if item['manifest']['name']!=repo(key,r):raise ValueError('receipt')
    login(api)
    state=LOCAL/'collection.json'
    if not state.exists():
        if any(c.title==COLLECTION for c in api.list_collections(owner=OWNER)):
            raise FileExistsError('existing collection')
        c=api.create_collection(COLLECTION,namespace=OWNER,private=False,exists_ok=False,
            description='Independent Base and Instruct fits at 4.5, 3 and 2.5 projection bits per weight.')
        atomic(state,dict(slug=c.slug))
    slug=read(state)['slug']
    c=api.get_collection(slug)
    if (c.owner!=OWNER or c.title!=COLLECTION or c.private or not slug.startswith(OWNER+'/')
        or any(i.item_id not in names or i.item_type!='model' for i in c.items)):
        raise ValueError('collection mismatch')
    for name in sorted(names-{i.item_id for i in c.items}):
        login(api)
        api.add_collection_item(slug,item_id=name,item_type='model')
    final=HfApi(endpoint=HUB,token=False).get_collection(slug)
    if {i.item_id for i in final.items}!=names:raise ValueError('collection coverage')
    atomic(LEDGER/'collection.json',dict(url=HUB+'/collections/'+slug,items=sorted(names)))

def main(action):
    if action not in ('check','upload','collection'):raise ValueError(action)
    LOCAL.mkdir(exist_ok=True,parents=True)
    with (LOCAL/'writer.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        api=HfApi(endpoint=HUB)
        if action=='collection':return collection(api)
        reports=[evidence(*p) for p in ALL]
        if len({r['loader'] for r in reports})!=1:raise ValueError('unequal code pins')
        if action=='check':
            print('six local packages and reloads passed',ident(reports))
            return
        login(api)
        for key,r in ALL:
            if (not (LOCAL/(title(key,r)+'.json')).exists() and not (LEDGER/(title(key,r)+'.json')).exists()
                and api.repo_exists(repo(key,r),repo_type='model')):raise FileExistsError(repo(key,r))
        for (key,r),record in zip(ALL,reports,strict=True):publication(api,key,r,record)

if __name__=='__main__':main(*sys.argv[1:])
