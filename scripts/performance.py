"""Join packed measurements with their own quality probe. Keep per-stream and aggregate speed distinct."""
from pathlib import Path
import csv,math,io,json,sys
from runtime.traces import REPORT,validate,digest,run as verify

def load(path):return json.loads(Path(path).read_bytes())
def rows(path):
    for f in sorted(path.glob('*.jsonl')):
        with f.open('rb') as z:yield from map(json.loads,z)
def metric(t,k,stat='median'):
    x=t['summary'][k]
    return None if x is None else x[stat]
def ratio(a,b):return a/b if a is not None and b else None

def observed(key,record,trace,q,freeze):
    validate(record,trace)
    c=q['spec']['case']
    if (q['spec']['shared']['freeze']!=freeze or c['key']!=key or c['manifest']!=freeze
            or trace['spec']['manifest']!=freeze or trace['spec']['code']!=q['spec']['implementation']):
        raise ValueError('quality or timing mismatch')
    for field in ('runtime','label','backend','artifact'):
        if c[field]!=record[field]:raise ValueError(field)
    if c['attention']!=trace['spec']['attention'] or c['attention']!=(
            'ggml' if c['runtime']=='ggml' else 'sdpa-aotriton-enabled'):
        raise ValueError('attention policy differs between timing and quality')
    u=q['summary']['metrics']['primary']
    for k in ('agreement','accuracy'):
        count=u['correct' if k=='accuracy' else 'matches']
        if not math.isclose(count*100/u['n'],u[k+'_pct']):raise ValueError(k)
    if not math.isclose(math.exp(u['nll']),u['perplexity']):raise ValueError('perplexity')
    workers=trace['workers']
    samples=[x for w in workers for x in w['measured']]
    prompts={x['prompt'] for x in samples}
    actual,=prompts
    d=dict(checkpoint=key,runtime=c['runtime'],backend=c['backend'],attention=c['attention'],method=c['label'],
        topology=record['topology'],batch_per_stream=record['batch'],natural=record['natural'],prompt_tokens=actual,
        generated_median=metric(record,'generated'),eos_stops=sum(s['stopped'] for s in samples),
        repetitions_per_stream=record['summary']['repeats'],streams=len(workers),
        quality_targets=u['n'],perplexity=u['perplexity'],agreement_pct=u['agreement_pct'],accuracy_pct=u['accuracy_pct'],
        first_ms=metric(record,'first_ms'),p95_first_ms=metric(record,'first_ms','p95'),
        prefill_tps=metric(record,'prefill_tps'),decode_tps=metric(record,'decode_tps'),
        step_ms=metric(record,'step_ms'),p95_step_ms=metric(record,'step_ms','p95'),
        aggregate_tps=metric(record,'aggregate_end_to_end_tps'),
        aggregate_sd=metric(record,'aggregate_end_to_end_tps','sd'),cold_load_s=max(record['summary']['cold_load_s']),
        model_file_bytes=trace['spec']['bytes'],peak_host_bytes_max_per_stream=max(w['all_memory']['peak_rss'] for w in workers))
    memory={}
    for measurements in record['measurements']:
        for card,info in measurements['devices'].items():
            if card in memory:raise ValueError('overlapping replicas')
            memory[card]=info
    for card in ('card1','card2'):
        info=memory.get(card)
        d[card+'_peak_bytes']=info['vram']['max'] if info else None
        d[card+'_incremental_bytes']=info['incremental_peak'] if info else None
        for counter in ('core_hz','memory_hz','power_uw'):
            d[card+'_'+counter]=info[counter]['median'] if info and info.get(counter) else None
    d['total_incremental_bytes']=sum(m['incremental_peak'] for m in memory.values())
    if record.get('placement'):
        plans=[p['mib'] for p in record['placement']]
        d['ggml_compute_buffer_mib']=sum(v for p in plans for k,v in p.items() if k.startswith('ROCm') and k.endswith('-compute'))
        d['torch_peak_allocated_max_per_stream']=None
    else:
        d['ggml_compute_buffer_mib']=None
        d['torch_peak_allocated_max_per_stream']=max(sum(a['peak'] for a in s['allocated']) for s in samples)
    d.update(case_id=record['id'],artifact=record['artifact'],input_hash=record['input_sha256'])
    return d

def ratios(group):
    same={d['runtime']:d for d in group if d['method']=='bf16'}
    if set(same)!={'torch','ggml'}:raise ValueError('missing BF16 path')
    for runtime in same:
        if not {'bf16','original','matched','4.5','3','2.5'}<={d['method'] for d in group if d['runtime']==runtime}:
            raise ValueError('missing control')
    fixed=all(not d['natural'] for d in group)
    fast=max(same.values(),key=lambda d:d['aggregate_tps'])
    for d in group:
        ref=same[d['runtime']]
        d['same_backend_prefill_vs_bf16']=ratio(d['prefill_tps'],ref['prefill_tps'])
        d['same_backend_decode_vs_bf16']=ratio(d['decode_tps'],ref['decode_tps']) if fixed else None
        d['same_backend_aggregate_vs_bf16']=ratio(d['aggregate_tps'],ref['aggregate_tps']) if fixed else None
        d['fastest_bf16_path']=fast['runtime'] if fixed else None
        d['aggregate_vs_fastest_bf16']=ratio(d['aggregate_tps'],fast['aggregate_tps']) if fixed else None
        d['same_backend_incremental_bytes_vs_bf16']=ratio(d['total_incremental_bytes'],ref['total_incremental_bytes'])
        for q in sorted(v['method'] for v in group if v['backend']=='conventional'):
            cmp,=[a for a in group if a['method']==q]
            d['aggregate_vs_'+q]=ratio(d['aggregate_tps'],cmp['aggregate_tps']) if fixed else None
            d['incremental_bytes_vs_'+q]=ratio(d['total_incremental_bytes'],cmp['total_incremental_bytes'])
    return group

def performance(key):
    name='deployment-'+key
    freeze=digest(load('configs/locked.json'))
    verify(name,False)
    summary=load(REPORT/(name+'.json'))
    grouped={}
    cached={}
    inputs=set()
    for rec,trace in zip(summary['rows'],rows(REPORT/'traces'/name),strict=True):
        k=rec['runtime'],rec['label']
        if k not in cached:cached[k]=load(Path('results/deployed')/key/k[0]/(k[1]+'.json'))
        q=cached[k]
        inputs.add(q['spec']['shared']['input'])
        d=observed(key,rec,trace,q,freeze)
        group=(d['topology'],d['natural'],d['prompt_tokens'],d['batch_per_stream'],d['input_hash'])
        grouped.setdefault(group,[]).append(d)
    if len(inputs)!=1 or len(grouped)!=27:raise ValueError('workload coverage')
    data=[d for group in grouped.values() for d in ratios(group)]
    dest=REPORT/('performance-'+key+'.csv')
    out=io.StringIO()
    csvout=csv.DictWriter(out,fieldnames=data[0].keys(),lineterminator='\n')
    csvout.writeheader()
    for row in data:csvout.writerow({k:'NA' if v is None else v for k,v in row.items()})
    tmp=dest.with_suffix('.partial')
    tmp.write_text(out.getvalue())
    tmp.replace(dest)
    print(key,len(data),'measurements joined to common-prefix scores')
if __name__=='__main__':
    for key in sys.argv[1:]:performance(key)
