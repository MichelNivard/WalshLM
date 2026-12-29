"""Install the measured dispatch in an unmodified WalshLM ggml HIP header."""
from pathlib import Path
import sys
from .adapt import tables
from .tuning import main as verify

SRC=Path(__file__).parent
BOUNDARY='template<int mode, int N>\nstatic void walsh_launch'
POINT='    dim3 threads(32,4), blocks((m+3)/4,(batch+N-1)/N);'
CALL='''    const int choice=wl_pick(mode,m,n,batch);
    if (choice) {
        int status=wl_selected<mode>(choice,(const unsigned char *)a->data,
            (const float *)dst->src[1]->data,(const float *)dst->src[2]->data,
            (float *)dst->data,n,m,batch,ctx.stream());
        GGML_ASSERT(status==0);
        return;
    }
'''

def baseline():
    return (SRC/'walsh-hip.h').read_text().replace('/*TABLES*/',tables()).replace('/*DECODE*/',(SRC/'decode.h').read_text())

def generate(header,choices):
    if header.count(BOUNDARY)!=1 or header.count(POINT)!=1:raise ValueError('kernel header')
    # Reuse the exact launch dimensions, kernel templates and checks from the event harness.
    src=(SRC/'probe.hip').read_text()
    launch=src[src.index('template<int mode>'):src.index('extern "C" int probe')]
    if launch.count('static int launch(')!=1 or 'hipGetLastError' not in launch:raise ValueError('HIP probe')
    kernels=(SRC/'tile.h').read_text()+'\n'+launch.replace('static int launch(','static int wl_selected(')
    return header.replace(BOUNDARY,kernels+'\n'+choices+'\n'+BOUNDARY).replace(POINT,CALL+POINT)

def install(tree):
    verify(True)
    dst=tree/'ggml/src/ggml-cuda/walsh.h'
    prev=dst.read_text()
    base=baseline()
    new=generate(base,(SRC/'choices.h').read_text())
    if prev==new:return
    if prev!=base:raise ValueError('unexpected changes in the HIP header, use a fresh adapted checkout')
    tmp=dst.with_suffix('.partial')
    tmp.write_text(new)
    tmp.replace(dst)

if __name__=='__main__':install(Path(sys.argv[1]))
