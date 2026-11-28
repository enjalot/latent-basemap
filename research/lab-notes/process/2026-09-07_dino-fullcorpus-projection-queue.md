# Both 6M DINO heads queued for full-corpus 2D projection

**Machine:** gsv
**Assets:** service `gsv:dino-6m-fullcorpus.service`; live status `gsv:/data/latent-basemap/sandbox/dino-6m-fullcorpus-20260907/status.json`; preflight `gsv:/data/latent-basemap/sandbox/dino-6m-fullcorpus-20260907/preflight.json`; viewer `http://gsv.local:8800/basemap-maps/latest-images/`.

Owner requested full-corpus projection through the 4M and both 6M heads, emphasizing memory/GPU care. The 4M CLIP full-corpus 2D export is already complete and reused. No 4M DINO checkpoint was found; this interpretation was stated to the owner. New work projects all 103,816,750 MONET rows through the completed 6M DINO full-1536 and PCA-768 heads.

## Launch state — 2026-09-07 14:56 UTC

The durable user service is **waiting for the existing sandbox GPU flock**. It also acquires the controller GPU lease before allocating CUDA, and refuses to start inference if another compute process is still present. The DINO 3D twin continues uninterrupted. At verification the waiting service used about 16 MiB of cgroup memory, 0.21 CPU seconds, and had no CUDA process. Completion is pending, not claimed here.

Limits: batch size 4,096; two CPU threads and 200% CPU quota; nice 10 / low CPU and IO weights; MemoryHigh 4 GiB and MemoryMax 8 GiB; PyTorch allocator limited to 15% of GPU memory (~4.8 GiB, plus CUDA overhead). Both heads share one streamed pass over the existing DINO columns. PCA uses the saved training mean/components and normalizes each transformed batch. No full-corpus PCA embedding cache is created. The two float32 coordinate arrays require ~1.66 GB total on `gsv:/data/`, with 1.3 TiB free at launch. Progress flushes every ~1M rows and resumes only with matching input/checkpoint/PCA identities.

CPU preflight passed on 64 spread-out training rows: full-corpus/training row join exact; PCA preprocessing maximum absolute error 3.73e-7; full/PCA head coordinate errors 7.63e-6 / 9.54e-6 against saved training maps. No GPU was used for preflight.

## Automatic completion path

Outputs are `gsv:/data/latent-basemap/sandbox/fullcorpus-dino-6m-2d/` and `gsv:/data/latent-basemap/sandbox/fullcorpus-dino-6m-pca768-2d/`. Partial coordinate filenames remain unpublished until finite checks pass. Manifests preserve pool-then-complement ordering, model/PCA hashes and joint two-head wall time. These runs project coordinates; they do not compute new reception scores.

After projection the process exits, releasing GPU locks. The service then rebuilds the comparison pages on CPU and runs the seven-map browser verification. The page exposes the new choices only when final coordinates and receipts exist. New comparisons after completion:

- `http://gsv.local:8800/basemap-maps/latest-images/?left=dino-6m-104m&right=dino-6m-pca768-104m`
- `http://gsv.local:8800/basemap-maps/latest-images/?left=clip-104m&right=dino-6m-pca768-104m`
- `http://gsv.local:8800/basemap-maps/latest-images/?left=dino-104m&right=dino-6m-104m`

Runtime source: `gsv:/home/enjalot/code/latent-basemap/experiments/sandbox/project_dino_6m_fullcorpus.py`; user unit: `gsv:/home/enjalot/.config/systemd/user/dino-6m-fullcorpus.service`. Inspect progress with `systemctl --user status dino-6m-fullcorpus` / `journalctl --user -u dino-6m-fullcorpus` on gsv. Restarting resumes a partial projection; completed matching projections are reused for a viewer retry.
