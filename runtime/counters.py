"""Verify AMD performance-monitoring counter sanity on a content-checked 128 MiB streaming copy."""
import csv,os,sys,subprocess,shutil
from pathlib import Path
from walshlm.queue import atomic,read,sha

CASES=dict(counters=['GL2C_MC_RDREQ','GL2C_MC_WRREQ'],
    wave=['TA_BUFFER_LOAD_WAVEFRONTS','TA_BUFFER_STORE_WAVEFRONTS','SQ_WAVES','SQ_INSTS_FLAT'],
    size=['GL2C_EA_RDREQ_'+str(k)+'B' for k in (32,64,96,128)])
ROOT=Path('.local/traffic')
EXPECTED='verified 134217728 read bytes and 134217728 written bytes per copy, six dispatches'
def compile_probe():
    sdk=Path(os.environ['ROCM_PATH'])
    dest=ROOT/'probe'
    gcc=Path(subprocess.check_output(['g++','-print-file-name=libstdc++.so'],text=True).strip()).parent
    subprocess.run([sdk/'llvm/bin/clang++','-O3','-std=c++17','--offload-arch=gfx1100','--gcc-install-dir='+str(gcc),
        '--rocm-path='+str(sdk),'-L'+str(sdk/'lib'),'-lamdhip64','runtime/traffic.hip','-o',dest],check=True)
    if EXPECTED not in subprocess.check_output([dest],text=True):raise ValueError('copy probe')
def inspect(folder,mode):
    result={}
    for name,counters in CASES.items():
        path,=list((folder/name).glob('**/*counter_collection.csv'))
        log=Path('.local/logs')/('prof-traffic'+('' if name=='counters' else '-'+name)+'.log') if mode=='busy' else folder/(name+'.log')
        if EXPECTED not in log.read_text():raise ValueError('copy check')
        vals={k:[] for k in counters}
        for row in csv.DictReader(path.open()):
            if (not row['Kernel_Name'].startswith('walsh_traffic_copy(') or int(row['Grid_Size'])!=524288 or
                int(row['Workgroup_Size'])!=256):raise ValueError('counter coverage')
            vals[row['Counter_Name']].append(float(row['Counter_Value']))
        if any(len(v)!=6 for v in vals.values()):raise ValueError('counter sample')
        result.update(vals)
    read_bytes=[sum(k*result['GL2C_EA_RDREQ_'+str(k)+'B'][j] for k in (32,64,96,128)) for j in range(6)]
    usable=(mode=='idle' and all(.65<=v/2**27<=1.35 for v in read_bytes)
            and all(v>0 for v in result['GL2C_MC_WRREQ']) and all(v==16384 for v in result['SQ_WAVES']))
    card='card'+str(int(os.environ['ROCR_VISIBLE_DEVICES'])+1)
    report=dict(copy_verified=True,per_dispatch_bytes_per_direction=2**27,condition=mode,
        power_mode=Path('/sys/class/drm',card,'device/power_dpm_force_performance_level').read_text().strip(),
        code={f:sha(f) for f in ('runtime/traffic.hip','runtime/counters.py','configs/profiler-packages.json')},
        gfx='gfx1100',wave32_expected=16384,counters=result,derived_read_bytes=read_bytes,
        passes_sanity=usable,device=card)
    atomic(Path('results')/('traffic-counter-'+mode+'.json'),report)
    print(mode,usable,read_bytes)
def run(mode):
    if mode=='busy':return inspect(ROOT,'busy')
    if mode!='idle':raise ValueError('unknown test')
    from runtime.measure import idle
    idle()
    folder=ROOT/'idle'
    folder.mkdir(parents=True,exist_ok=True)
    compile_probe()
    for name,counters in CASES.items():
        if Path('.local/STOP').exists():raise RuntimeError('stop requested')
        log=folder/(name+'.log')
        if not (folder/name).exists():
            with log.open('wb') as f:
                subprocess.run(['rocprofv3','--kernel-include-regex','walsh_traffic_copy','--pmc',*counters,
                       '--output-format','csv','-d',str(folder/name),'--',str(ROOT/'probe')],stdout=f,stderr=f,check=True)
    inspect(folder,mode)
if __name__=='__main__':run(sys.argv[1])
