"""Build the isolated HIP test library for the supported wave32 GPU."""
import os,subprocess
from pathlib import Path
from runtime.adapt import FORMATS,tables,UPSTREAM
from walshlm.queue import atomic,ident,sha

SRC=Path('runtime')
WORK=Path('.local/hip-probe')
TREE=Path(os.environ.get('LLAMA_TREE','.local/src/llama-range'))
FILES=['probe_build.py','probe.hip','tile.h','walsh-hip.h','decode.h','adapt.py']
def spec():
    return dict(code={f:sha(SRC/f) for f in FILES},upstream=UPSTREAM,header=sha(TREE/'ggml/include/ggml.h'),target='gfx1100')

def build():
    if subprocess.check_output(['git','-C',str(TREE),'rev-parse','HEAD'],text=True).strip()!=UPSTREAM:
        raise ValueError('check the llama.cpp checkout')
    root=WORK/ident(spec())
    root.mkdir(exist_ok=True,parents=True)
    wave=(SRC/'walsh-hip.h').read_text().split('template<int mode, int N>')[0]
    wave=wave.replace('/*TABLES*/',tables()).replace('/*DECODE*/',(SRC/'decode.h').read_text())
    (root/'wave.h').write_text(wave)
    cases=''.join('case '+str(i)+':return launch<'+str(i)+'>(variant,a,x,gain,d,n,m,batch,stream);\n' for i,_ in enumerate(FORMATS,144))
    (root/'probe.hip').write_text((SRC/'probe.hip').read_text().replace('/*CASES*/',cases))
    sdk=Path(os.environ['ROCM_PATH'])
    lib=root/'libprobe.so'
    gcc=Path(subprocess.check_output(['g++','-print-file-name=libstdc++.so'],text=True).strip()).parent
    subprocess.run([str(sdk/'llvm/bin/clang++'),'-O3','-std=c++17','-shared','-fPIC','--offload-arch=gfx1100',
        '--gcc-install-dir='+str(gcc),'--rocm-path='+str(sdk),'-I'+str(SRC),'-I'+str(TREE/'ggml/include'),'-L'+str(sdk/'lib'),'-lamdhip64',
        str(root/'probe.hip'),'-o',str(lib)],check=True)
    atomic(root/'receipt.json',dict(spec=spec(),sha256=sha(lib)))
    print('built',root.name)

if __name__=='__main__':build()
