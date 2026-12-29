"""Run one isolated method at a time. Synchronize independent replicas before each timed sequence."""
from pathlib import Path
import os,json,time,multiprocessing as mp,sys,itertools,traceback,random
import numpy as np
from runtime.latency import LENGTHS,BATCHES,STEPS,prompts,TorchSession,Worker,run
from runtime.monitor import Monitor,hardware
from walshlm.queue import atomic,read,sha,ident

def summary(values):
    a=np.asarray(values,dtype='d')
    return dict(median=float(np.median(a)),p95=float(np.percentile(a,95)),mean=float(np.mean(a)),
                min=float(a.min()),max=float(a.max()),sd=float(a.std(ddof=1)) if len(a)>1 else None)

def aggregate(outputs):
    timing=[]
    for trials in zip(*(x['measured'] for x in outputs),strict=True):
        longest=(max(t['end'] for t in trials)-min(t['start'] for t in trials))*1.e-9
        if longest<=0:raise ValueError('clock')
        total=sum(t['batch']*t['generated'] for t in trials)
        timing.append(total/longest)
    out=dict(replicas=len(outputs),repeats=len(timing),aggregate_end_to_end_tps=summary(timing))
    for k in ('prefill_tps','decode_tps','first_ms','seconds','generated'):
        values=[r[k] for x in outputs for r in x['measured'] if r[k] is not None]
        out[k]=summary(values) if values else None
    ms=[t for x in outputs for r in x['measured'] for t in r['step_ms']]
    out['step_ms']=summary(ms) if ms else None
    out['cold_load_s']=[x['load_time'] for x in outputs]
    out['response_hashes']=len({r['output_sha256'] for x in outputs for r in x['measured']})
    if len({r['input_sha256'] for x in outputs for r in x['measured']})!=1:raise ValueError('input changes')
    return out

def child(case,root,worker,barrier,fixture):
    try:
        topology=case['topology']
        visible=[] if topology=='cpu' else [0,1] if topology=='shard' else [worker]
        cards=['card'+str(i+1) for i in visible]
        os.environ['ROCR_VISIBLE_DEVICES']=','.join(map(str,visible))
        os.environ['TOKENIZERS_PARALLELISM']='false'
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(Path('.local/models')/case['key'],local_files_only=True)
        chat=case['key'].endswith('-Instruct')
        n,b=case['length'],case['batch']
        ids=prompts(tok,chat,n,b)
        stop=case['natural']
        if stop:
            if b!=1:raise ValueError('natural runs are single-stream')
            if chat:
                from walshlm.chat import prompt
                text=prompt(tok,[dict(role='user',content='What is a tide?'),
                                 dict(role='assistant',content='A tide is a rise or fall in sea level.'),
                                 dict(role='user',content='What causes it? Use one sentence.')])
            else:text=tok.encode('At sunrise the small fishing boat passed the lighthouse and',add_special_tokens=False)
            ids=np.array([text],dtype='<i4')
        with Monitor(cards,os.getpid()) as monitor:
            model=case['model']
            if case['runtime']=='torch':
                backend=case['backend']
                if not fixture and backend not in ('triton','bf16'):raise ValueError('invalid accelerated backend')
                engine=TorchSession(model,backend,topology=='shard',case.get('version',2))
            else:
                log=root/f'ggml-{worker}.log'
                engine=Worker(case['bin'],model,log,ngl=0 if fixture else 99,ctx=512 if fixture else 4352,seqs=b,threads=3)
                monitor.worker=engine.child.pid
            with engine:
                loaded=monitor.read()
                measured=[]
                warm=[]
                for j in range((1 if fixture else 2)+(2 if fixture else 7)):
                    if Path('.local/STOP').exists():raise RuntimeError('stop requested')
                    # Sleep only between measurements. Never throttle a timed iteration in flight.
                    while cards and min(hardware(k)['margin_mc'] for k in cards)<16000:
                        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
                        time.sleep(2)
                    if case['runtime']=='torch' and not fixture:
                        for i in range(len(visible)):engine.torch.cuda.reset_peak_memory_stats(i)
                    barrier.wait(timeout=1800)
                    begin=time.monotonic_ns()
                    r=run(engine,ids,5 if fixture else STEPS,(tok.eos_token_id,) if stop else ())
                    end=time.monotonic_ns()
                    r.update(start=begin,end=end)
                    if case['runtime']=='torch' and not fixture:
                        r['allocated']=[dict(peak=engine.torch.cuda.max_memory_allocated(i),
                            live=engine.torch.cuda.memory_allocated(i),reserved=engine.torch.cuda.memory_reserved(i),
                            peak_reserved=engine.torch.cuda.max_memory_reserved(i))
                            for i in range(len(visible))]
                    if j<(1 if fixture else 2):warm.append(r)
                    else:measured.append(r)
                    monitor.read()
                    if j+1==(1 if fixture else 2):offset=len(monitor.rows)
                report=dict(measured=measured,warmup=warm,load_time=engine.load_time,loaded=loaded,
                    before=monitor.before,all_memory=monitor.report(),timed_memory=monitor.report(offset))
        atomic(root/f'rank-{worker}.json',report)
    except BaseException:
        barrier.abort()
        traceback.print_exc()
        raise

def execute(case,root,fixture=False):
    if (case['topology']=='cpu')!=fixture:raise ValueError('CPU fixture only')
    if case['runtime'] not in ('torch','ggml') or case['topology'] not in ('single','replicas','shard','cpu'):
        raise ValueError('benchmark support')
    if case['batch'] not in BATCHES or case['length'] not in LENGTHS:raise ValueError('workload')
    if Path('.local/STOP').exists():raise RuntimeError('stop requested')
    count=2 if case['topology']=='replicas' else 1
    ctx=mp.get_context('spawn')
    barrier=ctx.Barrier(count)
    root.mkdir(exist_ok=True,parents=True)
    jobs=[ctx.Process(target=child,args=(case,root,i,barrier,fixture)) for i in range(count)]
    try:
        for p in jobs:p.start()
        for p in jobs:
            p.join(7200)
            if p.exitcode!=0:raise RuntimeError(('worker',p.pid,p.exitcode))
    finally:
        for p in jobs:
            if p.is_alive():p.terminate()
            if p.pid:p.join()
    results=[read(root/f'rank-{i}.json') for i in range(count)]
    return dict(summary=aggregate(results),workers=results)

def fixture(key):
    for runtime in ('torch','ggml'):
        path=Path('.local/models')/key if runtime=='torch' else Path('.local/gguf')/(key+'-bf16.gguf')
        item=dict(key=key,runtime=runtime,topology='cpu',batch=1,length=32,natural=False,
            model=str(path),backend='cpu-bf16',bin='.local/build-cpu/bin')
        root=Path('.local/fixture')/ident(item)
        record=execute(item,root,True)
        if record['summary']['response_hashes']!=1:raise ValueError('unexpected fixture variation')
        print(key,runtime,record['summary']['repeats'],record['summary']['response_hashes'],flush=True)
        atomic(root/'result.json',record)
if __name__=='__main__':
    if sys.argv[1]!='fixture':raise SystemExit('use the measurement schedule')
    fixture(sys.argv[2])
