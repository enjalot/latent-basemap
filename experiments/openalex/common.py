"""Small artifact helpers shared by the torch and cuVS environments."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path('/data/openalex-denseon/20261012T073823Z')
REVISION = '1f8903dca4664006d6c9ed633a4a017918ddf0c2'
GIB = 2**30


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 2**20), b''):
            h.update(block)
    return h.hexdigest()


def disk_guard(root, additional=0, reserve_gib=150):
    free = shutil.disk_usage(root).free
    if free < additional + reserve_gib * GIB:
        raise RuntimeError(f'Disk floor: {free / GIB:.2f} GiB free; '
                           f'need {additional / GIB:.2f} GiB plus {reserve_gib} GiB reserve')
    return free
