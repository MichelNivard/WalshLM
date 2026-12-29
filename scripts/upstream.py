"""Fetch the validation data referenced by the script-backed legacy tasks without executing their code."""
from pathlib import Path
import hashlib,subprocess
from scripts.corpora import files
from walshlm.queue import sha

def main():
    files('Rowan/hellaswag','218ec52e09a7e7462a5400043bb9a69a41d06b76',['data/validation-00000-of-00001.parquet'])
    folder=Path('.local/data/upstream')
    folder.mkdir(exist_ok=True,parents=True)
    for name,key,digest in [
        ('piqa','physicaliqa/physicaliqa-train-dev.zip','54d32a04f59a7e354396f321723c8d7ec35cc6b08506563d8d1ffcc15ce98ddd'),
        ('winogrande','winogrande/winogrande_1.1.zip','3619ab104d8be2977b25c90ff420cb42d491707dcc75362a1e5d22bc082b7318')]:
        path=folder/(name+'.zip')
        temp=path.with_suffix('.partial')
        if not path.exists():
            subprocess.run(['curl','-fsSL','--retry','4','https://storage.googleapis.com/ai2-mosaic/public/'+key,'-o',str(temp)],check=True)
            if sha(temp)!=digest:raise ValueError(name)
            temp.replace(path)
        if sha(path)!=digest:raise ValueError(name)
if __name__=='__main__':main()
