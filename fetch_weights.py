"""Install pinned model files, verify bytes and atomically replace each download."""
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

root=Path(__file__).resolve().parent

def checksum(path):
    with path.open('rb') as src:
        return hashlib.file_digest(src,'sha256').hexdigest()

if __name__=='__main__':
    folder=root/'weights'
    folder.mkdir(exist_ok=True)
    for name,spec in json.loads((root/'weights.json').read_text()).items():
        target=folder/(name+'.onnx')
        if not target.is_file() or checksum(target)!=spec['sha256']:
            with tempfile.TemporaryDirectory(dir=folder) as temp:
                path=Path(temp)/'download'
                with urlopen(spec['url'],timeout=180) as remote,path.open('wb') as out:
                    shutil.copyfileobj(remote,out)
                if checksum(path)!=spec['sha256']:
                    raise ValueError(f'Unexpected digest for {name}')
                path.replace(target)
        print(name,'OK')
