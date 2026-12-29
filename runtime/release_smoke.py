"""Smoke-test the packaged GGUF through the pinned CLI and a loopback-only server."""
import json,os,sys,subprocess,re,time,tempfile,socket,secrets
from pathlib import Path
from urllib.request import build_opener,Request,ProxyHandler,HTTPRedirectHandler
from walshlm.queue import atomic,read,sha,ident
from runtime.smoke import stamp
from release.verify import GENERATION,tokenizer,checksums
from release.prepare import LARGE,title,directory,RATES

class Local(HTTPRedirectHandler):
    def redirect_request(self,*args):raise ValueError('unexpected redirect')

def extract(s,chat,prompt):
    if chat:
        marker='> '+prompt+'\n'
        if marker not in s:raise ValueError('no CLI echo')
        s=s.split(marker,1)[1]
        s=re.split(r'\n\[ Prompt:|\nExiting\.\.\.',s)[0]
    elif s.startswith(prompt):raise ValueError('unexpected CLI echo')
    return stamp(s.strip())

def verify_placement(log,arch):
    text=log.read_text(errors='replace')
    assigned=re.findall(r'layer\s+(\d+) assigned to device (\w+)',text)
    layers={int(n):name for n,name in assigned if int(n)<24}
    want='ROCm0' if arch=='hip' else 'CPU'
    if layers!={i:want for i in range(24)}:raise ValueError(('CLI/server placement',layers))
    return {want:len(layers)}

def test(folder,arch,exe,out):
    log=Path('.local/logs')/('interface-'+folder.name+'-'+arch)
    if arch not in ('hip','cpu'):raise ValueError('backend')
    if arch=='hip' and len(os.environ['ROCR_VISIBLE_DEVICES'].split(','))!=1:raise ValueError('one discrete card')
    checksums(folder)
    key=read(folder/'verification.json')['key']
    chat=key.endswith('Instruct')
    tok=tokenizer(folder)
    text=GENERATION[int(chat)]
    binary=exe/('llama-cli' if chat else 'llama-completion')
    base=['-m',str(folder/'model.gguf'),'-ngl','99' if arch=='hip' else '0','-ctk','bf16','-ctv','bf16',
          '-c','512','-t','3','--fit','off','--no-warmup','--temp','0','--seed','1729','-lv','5']
    options=['--simple-io','--single-turn','--color','off','--jinja'] if chat else ['--no-display-prompt']
    row=dict(key=key,arch=arch,gguf=sha(folder/'model.gguf'),server=[],script=sha(__file__))
    cli=log.with_suffix(log.suffix+'.cli')
    with cli.open('wb') as f:
        res=subprocess.run([binary,*base,*options,'-n','24','-p',text],stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,stderr=f,timeout=420,check=True)
    s=res.stdout.decode(errors='replace')
    Path(str(log)+'.out').write_text(s)
    row['cli']=dict(**extract(s,chat,text),layers=verify_placement(cli,arch))
    with socket.socket() as test:
        test.bind(('127.0.0.1',0))
        port=test.getsockname()[1]
    url=f'http://127.0.0.1:{port}'
    http=build_opener(ProxyHandler({}),Local())
    secret=secrets.token_urlsafe(32)
    def post(path,data):
        r=Request(url+path,data=json.dumps(data).encode(),headers={
            'Content-Type':'application/json','Authorization':'Bearer '+secret})
        with http.open(r,timeout=420) as response:return json.load(response)
    srv=Path(str(log)+'.server')
    with srv.open('wb') as f:
        p=subprocess.Popen([exe/'llama-server',*base,'--no-ui','--host','127.0.0.1',
            '--port',str(port),'-np','1'],stdout=f,stderr=f,stdin=subprocess.DEVNULL,
            env=dict(os.environ,LLAMA_API_KEY=secret))
        try:
            limit=time.monotonic()+240
            while time.monotonic()<limit:
                if p.poll() is not None:raise RuntimeError('server exited')
                try:
                    with http.open(url+'/health',timeout=2) as r:
                        if r.status==200:break
                except OSError:time.sleep(.4)
            else:raise TimeoutError('server startup')
            history=[]
            for msg in (GENERATION[1:] if chat else GENERATION[:1]):
                payload=dict(max_tokens=24,temperature=0,stream=False,seed=1729)
                if chat:
                    history.append(dict(role='user',content=msg))
                    payload['messages']=history
                    rendered=post('/apply-template',dict(messages=history))['prompt']
                    reference=tok.apply_chat_template(history,tokenize=False,add_generation_prompt=True)
                    if rendered!=reference:raise ValueError(('template mismatch',len(rendered),len(reference)))
                    route='/v1/chat/completions'
                else:
                    payload['prompt']=rendered=msg
                    route='/v1/completions'
                exact=tok.encode(rendered,add_special_tokens=False)
                ids=post('/tokenize',dict(content=rendered,parse_special=True,add_special=True))['tokens']
                if ids!=exact:raise ValueError(('prompt token mismatch',ids,exact))
                reply=post(route,payload)
                result=reply['choices'][0]
                answer=result['message']['content'] if chat else result['text']
                if chat:history.append(dict(role='assistant',content=answer))
                usage=reply['usage']
                if usage['prompt_tokens']!=len(ids) or not 1<=usage['completion_tokens']<=24:raise ValueError(usage)
                if result['finish_reason'] not in ('stop','length'):raise ValueError('stop reason')
                if any(t in answer for t in ('<|im_end|>','<|im_start|>')):raise ValueError('role or EOT leakage')
                row['server'].append(dict(**stamp(answer.strip()),tokens=usage,reason=result['finish_reason'],
                    prompt=ident(ids),native_token_match=True,template_bytes_match=True if chat else None))
        finally:
            if p.poll() is None:p.terminate()
            try:p.wait(timeout=20)
            except subprocess.TimeoutExpired:p.kill();p.wait()
    row['server_layers']=verify_placement(srv,arch)
    row['first_response_same_trimmed']=row['cli']['digest']==row['server'][0]['digest']
    atomic(out,row)
    return row

def main(arch,draft=False):
    exe=Path(os.environ.get('LLAMA_BUILD','.local/range-'+arch))/'bin'
    for key in LARGE:
        for rate in (('4.5',) if draft else RATES):
            if Path('.local/STOP').exists():raise RuntimeError('stop requested')
            folder=directory(key,rate,draft)
            out=Path('results/interfaces')/('rehearsal' if draft else 'release')/folder.name/(arch+'.json')
            if out.exists():
                row=read(out)
                if row['gguf']!=sha(folder/'model.gguf') or row['script']!=sha(__file__):raise ValueError('stale result')
            else:row=test(folder,arch,exe,out)
            print(folder.name,row['first_response_same_trimmed'],[s['reason'] for s in row['server']],flush=True)
if __name__=='__main__':main(sys.argv[1],'--preflight' in sys.argv)
