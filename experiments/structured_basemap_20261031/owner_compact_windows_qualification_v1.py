from pathlib import Path
import sys,time,traceback
from threadpoolctl import threadpool_limits
from .durable_common import read,write
from .architecture_compact_windows_v1 import qualify

def main(path):
    spec=read(path);out=Path(spec['output']);out.mkdir(parents=True,exist_ok=True);start=time.monotonic()
    try:
        with threadpool_limits(1):result=qualify()
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False));raise
if __name__=='__main__':main(sys.argv[1])
