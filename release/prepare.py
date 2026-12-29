"""Prepare explicit public files from a frozen decision. Development rehearsals stay private."""
import re,sys,tempfile,os,shutil,subprocess
from pathlib import Path
from walshlm.queue import sha,read,atomic,ident
from walshlm.model import CONFIG_FILES
from evaluation.freeze import KEYS,RATES,FROZEN,gate
from runtime.adapt import UPSTREAM
from release.verify import checksums,CASES,GENERATION

OWNER='MichelNivard'
REPO='https://github.com/'+OWNER+'/WalshLM'
LARGE=KEYS[-2:]
ITEMS={'verification.json','packed.safetensors','walshlm.json','LICENSE','NOTICE.md','README.md','model.gguf',
       'SHA256SUMS',*CONFIG_FILES}
def title(key,r):
    if key not in LARGE or r not in RATES:raise ValueError('release scope')
    variant='Instruct' if key.endswith('Instruct') else 'Base'
    return 'SmolLM2-1.7B-'+variant+'-WalshLM-'+r+'bpw'

def repo(key,r):return OWNER+'/'+title(key,r)
def directory(key,r,draft=False):
    return Path('.local')/('rehearsal' if draft else 'release')/title(key,r)

def privacy(folder):
    expected=checksums(folder)|{'SHA256SUMS'}
    if expected!={x.name for x in folder.iterdir()} or not expected<=ITEMS:raise ValueError('unexpected release files')
    private=re.compile(rb'[/]home/|[/]Users/|[/]mnt/data/|\.local/|file:///|[A-Za-z]:\\Users\\|X-Amz-(?:Credential|Signature)=|(?:hf_|gh[pousr]_)[a-zA-Z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|-----BEGIN [A-Z ]*PRIVATE KEY',re.I)
    for name in sorted(expected):
        f=folder/name
        if not f.is_file() or f.is_symlink():raise ValueError('require regular files')
        with f.open('rb') as h:
            if name=='packed.safetensors':
                n=int.from_bytes(h.read(8),'little')
                if n>2**20:raise ValueError('oversized header')
                data=h.read(n)
            elif name=='model.gguf':
                if h.read(4)!=b'GGUF':raise ValueError('expected GGUF')
                data=h.read(4*2**20)
            else:data=h.read()
        if private.search(data):raise ValueError('private metadata in '+name)
    return sorted(expected)

def card(key,r,meta,gg,info,quality,draft):
    chat=key.endswith('Instruct')
    mode='Instruct' if chat else 'Base'
    source='HuggingFaceTB/'+key
    rev=info['loader']
    commit=info['source_revision']
    args='--chat "What is a tide?" --chat "What causes it?"' if chat else '--prompt "The library bell rang at noon, and the last visitor"'
    use='Supply each user turn with a separate `--chat` argument. The loader applies the native chat template.' if chat else 'Use raw completion prompts. This checkpoint has no chat template.'
    target='assistant content in reference conversations' if chat else 'plain text and source code'
    lead='Private rehearsal. No locked scores have been used.' if draft else 'The table uses the locked common-prefix evaluation of the decoded payload.'
    cli='llama-cli' if chat else 'llama-completion'
    opts='--simple-io --single-turn --color off --jinja' if chat else '--no-display-prompt'
    cli_prompt=GENERATION[int(chat)]
    benchmarks=''
    if not draft:
        if len(set(v['n'] for v in quality.values()))!=1 or quality['BF16']['agreement_pct']!=100:
            raise ValueError('incompatible model card panel')
        from .scorecard import panel
        benchmarks=panel(key,r,rev,quality,REPO)
    table=['| Method | Perplexity ↓ | BF16 agreement ↑ | True next-token accuracy ↑ |',
           '|---|---:|---:|---:|']
    for label,q in quality.items():
        table.append(f"| {label} | {q['perplexity']:.4f} | {q['matches']:,}/{q['n']:,} ({q['agreement_pct']:.2f}%) | {q['correct']:,}/{q['n']:,} ({q['accuracy_pct']:.2f}%) |")
    table='\n'.join(table)
    return f"""---
license: apache-2.0
base_model: {source}
base_model_relation: quantized
language:
- en
pipeline_tag: text-generation
tags:
- walshlm
- smollm2
- gguf
- quantized
---

# SmolLM2 1.7B {mode} at {r} projection bits

This is a weight-only derivative of [{source}](https://huggingface.co/{source}/tree/{commit}). The projection format is `{meta['mode']}`. The [WalshLM loader]({REPO}/tree/{rev}) is required. The model includes every weight needed to generate text. {use}

## Run locally

Install PyTorch for your platform and the pinned loader in a clean Python 3.12 environment. The command downloads both supported storage formats. Each is a standalone copy of the model.

```bash
python -m pip install 'git+{REPO}.git@{rev}'
hf download {repo(key,r)} --local-dir model
(cd model && sha256sum -c SHA256SUMS)
walshlm model --backend decoded --device cpu --new-tokens 48 {args}
```

The example decodes the projections to BF16 once on CPU. For direct packed execution on the tested ROCm setup, install the [recorded environment]({REPO}/blob/{rev}/configs/rocm.lock) and use `--backend triton --device cuda --kernel 3`. PyTorch uses the cuda device name on ROCm. A slower portable block decoder is available with `--backend cpu-reference --device cpu`.

The GGUF file needs [the WalshLM adapter]({REPO}/tree/{rev}/runtime) on llama.cpp revision `{UPSTREAM}`. Stock llama.cpp cannot read these custom types. Use the [build and verification instructions]({REPO}/blob/{rev}/runtime/README.md) at the pinned revision. For example, with the patched binaries on your PATH, run the following on CPU.

```bash
{cli} -m model/model.gguf -ngl 0 -ctk bf16 -ctv bf16 -c 512 -t 3 --fit off --no-warmup --temp 0 --seed 1729 {opts} -n 24 -p "{cli_prompt}"
```

With the HIP build and one supported Radeon visible, change `-ngl 0` to `-ngl 99`. The two weight files are alternate representations of this fit. Choose one for inference.

## Quality and limitations

{lead} Evaluation covers {target}. Agreement counts top predictions matching the original BF16 model. Accuracy counts predictions matching the observed token. Generation is evaluated separately in the [research project]({REPO}).

{table}

Original NVFP4 uses the unrefined absmax reference. Matched NVFP4 uses the same calibration treatment as this fit. All NVFP4 controls retain their 4.5-bit projection payload. Strongest NVFP4 uses the development selection and may coincide with the matched control. Each row uses the same reference prefixes. A difference in agreement alone does not establish a difference in task success.

{benchmarks}The compressed checkpoint can change predictions even when the source has high confidence. It can produce incorrect or unsafe text. Review important outputs. The performance measurements apply to the software and hardware in the study.

## Storage

All {len(meta['projections'])} attention and MLP projections are compressed. Their {meta['projection_count']:,} weights occupy {meta['projection_bytes']:,} bytes, including scales, or {8*meta["projection_bytes"]/meta["projection_count"]:.7f} bits per projection weight. Tied embeddings and other uncompressed parameters are preserved. The nominal {r} bits apply to projections under the [format convention]({REPO}/blob/{rev}/FORMAT.md). The files contain {meta['params']:,} unique parameters.

| File | Bytes | Bits per unique parameter |
|---|---:|---:|
| packed.safetensors | {meta['file_bytes']:,} | {8*meta['file_bytes']/meta['params']:.5f} |
| model.gguf | {gg['file_bytes']:,} | {gg['file_bits_per_parameter']:.5f} |

The repository includes both files, configuration, tokenizer, provenance, smoke-test predictions, license and checksums. No calibration data or source BF16 model is required for inference. Calibration used seed 1729 and a checkpoint-specific BF16 teacher. The fit ID is `{info['run']}`. See the [run registry]({REPO}/blob/{rev}/results/registry.json) for the full optimization settings.

## Attribution

Hugging Face released the underlying SmolLM2 weights. This derivative changes the projection representation and fitted values. The code, experiments and accompanying text were developed for Michel Nivard with OpenAI Codex assistance. See LICENSE and NOTICE.md.
"""

def prepare(key,r,revision,draft=False):
    if not re.fullmatch('[0-9a-f]{40}',revision):raise ValueError('pinned Git revision')
    if subprocess.check_output(['git','rev-parse',revision+'^{commit}'],text=True).strip()!=revision:raise ValueError('loader pin')
    dest=directory(key,r,draft)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if draft:
        if r!='4.5':raise ValueError('only the prerelease format fixture')
        rid=read(Path('.local/grid')/key/'wide/wide-000.json')['id']
        source=Path('.local/fitted')/key/rid
        row=read(Path('results/dev/fitted')/key/(rid+'.json'))
        report=read(Path('results')/('range-quality-'+key+'.json'))
        first=next(z for z in report['rows'] if z['method']=='w4-wide')
        if row['method']!=first['summary']['method']:raise ValueError('preflight')
        quality={label:first['references'][label]['total'] for label in ('bf16','original','matched')}
        quality['WalshLM']=row['total']
    else:
        source,entry,freeze=gate(key,r)
        rid=entry['run']
        decision=read(Path('results/choices')/(key+'.json'))
        match=decision['methods'][r]['match']
        quality={}
        for label,alias in [('BF16','bf16'),('Original NVFP4','original'),('Matched NVFP4',match),
                            ('Strongest NVFP4','strongest'),('WalshLM',r)]:
            q=read(Path('results/quality')/key/'decoded/main'/(alias+'.json'))
            if q['spec']['freeze']!=freeze or q['method']!=alias:raise ValueError('quality manifest')
            quality[label]=q['summary']['metrics']['primary']
    meta=read(source/'walshlm.json')
    config=meta['provenance']['config']
    digest=meta['sha256']['packed.safetensors']
    if config['key']!=key or config['seed']!=1729 or meta['provenance']['run']!=rid:raise ValueError('lineage')
    if not draft and digest!=entry['hashes']['packed.safetensors']:raise ValueError('locked digest')
    if meta['projection_bytes']!=read(Path('results')/('source-'+key+'.json'))['budget_bytes'][RATES.index(r)]:
        raise ValueError('rate mismatch')
    info=dict(run=rid,key=key,rate=r,seed=1729,source_revision=config['revision'],loader=revision,
              repository=repo(key,r),draft=draft)
    meta['provenance']=info
    gguf=Path('.local/gguf')/('preflight' if draft else 'locked')/(key+'-'+digest+'.gguf')
    gg=read(gguf.with_suffix('.json'))
    if (gg['spec']['digest']!=digest or gg['spec']['draft']!=draft or not gg['round_trip'] or
        gg['projection_bytes']!=meta['projection_bytes'] or gg['sha256']!=sha(gguf)):raise ValueError('GGUF mismatch')
    fixture=Path('.local/golden')/(key+'.json')
    golden=read(fixture)
    if (golden['source']!=read(Path('results')/('source-'+key+'.json'))['sha256']['model.safetensors']
        or golden['cases']!=ident(CASES) or golden['key']!=key):raise ValueError('verification fixture')
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path=Path(tmp)/'model'
        path.mkdir()
        for f,d in meta['sha256'].items():
            if f not in {*CONFIG_FILES,'packed.safetensors'} or sha(source/f)!=d:raise ValueError('invalid source')
            if f=='packed.safetensors':os.link(source/f,path/f)
            else:shutil.copyfile(source/f,path/f)
        os.link(gguf,path/'model.gguf')
        for f in ('NOTICE.md','LICENSE'):shutil.copyfile(f,path/f)
        shutil.copyfile(fixture,path/'verification.json')
        atomic(path/'walshlm.json',meta)
        (path/'README.md').write_text(card(key,r,meta,gg,info,quality,draft))
        files={p.name:sha(p) for p in path.iterdir()}
        (path/'SHA256SUMS').write_text(''.join(f'{files[f]}  {f}\n' for f in sorted(files)))
        privacy(path)
        if dest.exists():
            if sha(dest/'SHA256SUMS')!=sha(path/'SHA256SUMS'):raise FileExistsError('preserve the previous package')
            privacy(dest)
        else:path.rename(dest)
    print(title(key,r),sha(dest/'SHA256SUMS'),flush=True)

if __name__=='__main__':
    for key in LARGE:
        for r in (('4.5',) if '--preflight' in sys.argv else RATES):
            prepare(key,r,sys.argv[1],'--preflight' in sys.argv)
