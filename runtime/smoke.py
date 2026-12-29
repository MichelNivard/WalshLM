"""Use the local CLI and the loopback-only server on development files."""
from pathlib import Path
import urllib.request,urllib.error,subprocess,sys,socket,time,json,hashlib
from walshlm.queue import atomic,sha

def stamp(s):
    if not s.strip():raise RuntimeError('empty output')
    return dict(chars=len(s),digest=hashlib.sha256(s.encode()).hexdigest())

def run(arch):
    b=Path('.local/build-'+arch+'/bin')
    d=Path('.local/logs')
    results=[]
    for chat,mode in [(True,'pair'),(False,'w2')]:
        k='SmolLM2-135M'+('-Instruct' if chat else '')
        model=Path('.local/gguf')/(k+'-'+mode+'.gguf')
        row=dict(model=model.name,sha=sha(model),arch=arch)
        args=['-m',str(model),'-ngl','99' if arch=='hip' else '0','-ctk','bf16','-ctv','bf16',
              '-c','512','-t','3','--no-warmup','--temp','0','--seed','1729']
        if chat:
            with (d/f'cli-{arch}.log').open('wb') as f:
                out=subprocess.run([str(b/'llama-cli'),*args,'--simple-io','--single-turn','--color','off',
                    '--no-display-prompt','-n','16','-p','What is the opposite of cold?'],stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,stderr=f,timeout=240,check=True)
            text=out.stdout.decode(errors='replace')
            (d/f'cli-{arch}.out').write_text(text)
            row['cli']=stamp(text)
        with socket.socket() as test:
            test.bind(('127.0.0.1',0))
            port=test.getsockname()[1]
        url=f'http://127.0.0.1:{port}'
        with (d/f'server-{arch}-{mode}.log').open('wb') as f:
            p=subprocess.Popen([str(b/'llama-server'),*args,'--no-webui','--host','127.0.0.1',
                '--port',str(port),'-np','1'],stdout=f,stderr=f)
            try:
                http=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                limit=time.monotonic()+180
                while time.monotonic()<limit:
                    if p.poll() is not None:raise RuntimeError('server exited')
                    try:
                        with http.open(url+'/health',timeout=2) as r:
                            if r.status==200:break
                    except OSError:time.sleep(.4)
                else:raise TimeoutError('server startup')
                history=[]
                row['server']=[]
                for turn in range(2 if chat else 1):
                    payload=dict(max_tokens=16,temperature=0,stream=False,seed=1729)
                    if chat:
                        history.append(dict(role='user',content=['Name one color.','Repeat that color.'][turn]))
                        payload['messages']=history
                        route='/v1/chat/completions'
                    else:
                        payload['prompt']='The boiling point of water at sea level is'
                        route='/v1/completions'
                    req=urllib.request.Request(url+route,data=json.dumps(payload).encode(),
                        headers={'Content-Type':'application/json'})
                    with http.open(req,timeout=180) as r:reply=json.load(r)
                    result=reply['choices'][0]
                    s=result['message']['content'] if chat else result['text']
                    if chat:history.append(dict(role='assistant',content=s))
                    row['server'].append(dict(**stamp(s),tokens=reply['usage'],reason=result['finish_reason']))
                    (d/f'server-{arch}-{mode}-{turn}.out').write_text(s)
            finally:
                if p.poll() is None:p.terminate()
                try:p.wait(timeout=20)
                except subprocess.TimeoutExpired:p.kill();p.wait()
        print(model.name,row['server'],flush=True)
        results.append(row)
    atomic(Path('results')/('ggml-smoke-'+arch+'.json'),results)
if __name__=='__main__':run(sys.argv[1])
