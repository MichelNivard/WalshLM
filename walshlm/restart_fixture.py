import os,time,torch

def work(run):
    g=torch.Generator().manual_seed(run.cfg['seed'])
    x=torch.zeros(16,16)
    if run.done:
        saved=run.load()
        g.set_state(saved['rng'])
        x=saved['student']
    for i in range(len(run.done),run.cfg['layers']):
        run.current=f'layer-{i}'
        x=torch.tanh(x+torch.randn(x.shape,generator=g))
        run.commit(run.current,dict(student=x,rng=g.get_state()))
        if os.getenv('WALSH_TEST_CRASH') and i==1:
            os._exit(37)
    return dict(norm=x.norm().item())
