"""S0 downloads: DINOv2 ViT-g/14 (needed for S0.4 embedding), WILDS RxRx1, and RxRx3-core (images + OpenPhenom + metadata).
Checks listed sizes first (< 25 GiB each) and writes exclusively under /data2/latent-basemap-research/local-surgery-20261123/s0/.
"""
import json, os, tarfile, time
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

S0 = Path('/data2/latent-basemap-research/local-surgery-20261123/s0')
os.environ['HF_HOME'] = str(S0 / 'hf_cache')
os.environ['HF_HUB_CACHE'] = str(S0 / 'hf_cache' / 'hub')
os.environ['TMPDIR'] = str(S0 / 'tmp')
(S0 / 'tmp').mkdir(parents=True, exist_ok=True)
(S0 / 'raw' / 'rxrx1').mkdir(parents=True, exist_ok=True)
(S0 / 'raw' / 'rxrx3-core').mkdir(parents=True, exist_ok=True)
(S0 / 'models' / 'dinov2-giant').mkdir(parents=True, exist_ok=True)

LIMIT_BYTES = 25 * (1024 ** 3)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def check_and_download():
    api = HfApi()
    rec = {'utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'downloads': {}}

    # 1. DINOv2 ViT-g/14 weights (4.23 GiB)
    t0 = time.monotonic()
    info_dino = api.model_info('facebook/dinov2-giant', files_metadata=True)
    dino_files = ['config.json', 'preprocessor_config.json', 'model.safetensors']
    dino_bytes = sum((f.size or 0) for f in info_dino.siblings if f.rfilename in dino_files)
    log(f'dinov2-giant listed size: {dino_bytes / 1024**3:.2f} GiB')
    assert dino_bytes < LIMIT_BYTES
    dino_dir = S0 / 'models' / 'dinov2-giant'
    for fn in dino_files:
        if not (dino_dir / fn).exists():
            hf_hub_download('facebook/dinov2-giant', filename=fn, repo_type='model', local_dir=str(dino_dir))
    rec['downloads']['dinov2-giant'] = {'bytes': dino_bytes, 'seconds': round(time.monotonic() - t0, 1), 'dir': str(dino_dir)}
    log('dinov2-giant ready', rec['downloads']['dinov2-giant'])

    # 2. WILDS RxRx1 (6.90 GiB)
    t0 = time.monotonic()
    info_r1 = api.dataset_info('pangwei/wilds-rxrx1', files_metadata=True)
    r1_size = sum((f.size or 0) for f in info_r1.siblings if f.rfilename == 'rxrx1_v1.0.tar.gz')
    log(f'rxrx1 listed size: {r1_size / 1024**3:.2f} GiB')
    assert 0 < r1_size < LIMIT_BYTES
    r1_dir = S0 / 'raw' / 'rxrx1'
    r1_done = r1_dir / 'metadata.csv'
    if not r1_done.exists():
        tar_path = r1_dir / 'rxrx1_v1.0.tar.gz'
        if not tar_path.exists() or tar_path.stat().st_size != r1_size:
            hf_hub_download('pangwei/wilds-rxrx1', filename='rxrx1_v1.0.tar.gz', repo_type='dataset', local_dir=str(r1_dir))
        log('extracting rxrx1_v1.0.tar.gz ...')
        with tarfile.open(tar_path, 'r:gz') as tf:
            tf.extractall(path=r1_dir)
        assert r1_done.exists(), 'rxrx1 extraction missing metadata.csv'
    tar_path = r1_dir / 'rxrx1_v1.0.tar.gz'
    if tar_path.exists() and r1_done.exists():
        tar_path.unlink()
        log('removed rxrx1_v1.0.tar.gz after verifying extraction')
    rec['downloads']['rxrx1'] = {'listed_bytes': r1_size, 'seconds': round(time.monotonic() - t0, 1), 'dir': str(r1_dir)}
    log('rxrx1 ready', rec['downloads']['rxrx1'])

    # 3. RxRx3-core (images + metadata + OpenPhenom embeddings: ~16.7 GiB)
    t0 = time.monotonic()
    info_r3 = api.dataset_info('recursionpharma/rxrx3-core', files_metadata=True)
    r3_patterns = ['metadata_rxrx3_core.csv', 'OpenPhenom_rxrx3_core_embeddings.parquet', 'LICENSE', 'README.md', 'data/train-*.parquet']
    r3_files = [f for f in info_r3.siblings if (
        f.rfilename in ('metadata_rxrx3_core.csv', 'OpenPhenom_rxrx3_core_embeddings.parquet', 'LICENSE', 'README.md')
        or f.rfilename.startswith('data/train-')
    )]
    r3_bytes = sum((f.size or 0) for f in r3_files)
    log(f'rxrx3-core selected files ({len(r3_files)}) listed size: {r3_bytes / 1024**3:.2f} GiB')
    assert 0 < r3_bytes < LIMIT_BYTES
    r3_dir = S0 / 'raw' / 'rxrx3-core'
    snapshot_download(
        'recursionpharma/rxrx3-core',
        repo_type='dataset',
        local_dir=str(r3_dir),
        allow_patterns=r3_patterns,
        max_workers=4,
    )
    rec['downloads']['rxrx3-core'] = {'listed_bytes': r3_bytes, 'n_files': len(r3_files), 'seconds': round(time.monotonic() - t0, 1), 'dir': str(r3_dir)}
    log('rxrx3-core ready', rec['downloads']['rxrx3-core'])

    (S0 / 'downloads.json').write_text(json.dumps(rec, indent=1))
    log('ALL DOWNLOADS COMPLETE')


if __name__ == '__main__':
    check_and_download()
