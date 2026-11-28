"""State/receipt writes durable through file replacement and directory sync."""
from .common import *


def sync_directory(path):
    fd=os.open(path,os.O_DIRECTORY)
    try:os.fsync(fd)
    finally:os.close(fd)


def mkdir_durable(path):
    path=Path(path)
    missing=[];current=path
    while not current.exists():missing.append(current);current=current.parent
    path.mkdir(parents=True,exist_ok=True)
    for entry in reversed(missing):sync_directory(entry.parent)


def write(path,value):
    path=Path(path);mkdir_durable(path.parent)
    temporary=path.with_name(path.name+f'.{os.getpid()}.tmp')
    with temporary.open('w') as f:
        f.write(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
        f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)
    sync_directory(path.parent)


def immutable(path,value):
    path=Path(path)
    if path.exists():assert read(path)==value,f'Immutable record exists: {path}'
    else:write(path,value)
