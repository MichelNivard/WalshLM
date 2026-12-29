"""Copy the pinned code to an isolated directory and remove the unused, network-loading BLEURT registration."""
from pathlib import Path
import shutil,hashlib,subprocess
root=Path('.local/src/lighteval')
if subprocess.check_output(['git','-C',root,'rev-parse','HEAD'],text=True).strip()!='ea46419a93fb390e8f694f7c6c64c1e684487c9d':
    raise ValueError('LightEval checkout')
subprocess.run(['git','-C',root,'diff','--exit-code','HEAD','--','src'],check=True)
target=Path('.local/reference/lighteval')
shutil.copytree(root/'src/lighteval',target,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
p=target/'metrics/metrics.py'
if hashlib.sha256(p.read_bytes()).hexdigest()!='1a2a971add72dd6409a6ae995982b23e28cb5712a596032ea9f5fcb61b615328':
    raise ValueError('metric registry')
s=p.read_text()
p.write_text(s[:s.index('    bleurt = SampleLevelMetric(')]+s[s.index('    byte_perplexity = CorpusLevelMetric('):])

p=target/'data.py'
s=p.read_text()
old='from torch.utils.data.distributed import DistributedSampler, T_co'
assert s.count(old)==1
p.write_text(s.replace(old,'from torch.utils.data.distributed import DistributedSampler\nfrom typing import TypeVar\nT_co=TypeVar("T_co",covariant=True)'))
