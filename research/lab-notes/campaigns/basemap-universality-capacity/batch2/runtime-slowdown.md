# Runtime slowdown and bounded continuation

The MONET coverage-selected1M fit initially sustained roughly130–150 successful updates per second, then fell to about16 while remaining numerically finite apart from the separately counted AMP overflow skips. GPU utilization fell to roughly5–10%. The original4,800second wall bound and650,874-update scientific horizon remain unchanged. A timeout is an unfinished comparison, not a negative result for coverage selection.

Two bounded operational probes changed only the owned process scheduling:

| Probe | Before mean GPU utilization | During probe | Action |
|---|---:|---:|---|
| Restrict fit threads to CPU0,1 within its existing0–3 reservation | 8.33% | 7.83% | Original mask restored |
| Pause only the owned CPU density projection for32seconds | 8.25% | 7.50% | Projection resumed; independent watchdog also guaranteed resumption |

Neither comparison supports the tested local scheduling explanation. These are temporal probes under a changing host workload, not randomized causal estimates. Other local CPU work overlapped the slowdown, but that coincidence does not establish its cause. Cgroup CPU quota and memory-high counters showed no enforced throttling; the host retained ample available RAM. The cause remains unresolved. We will not keep sweeping affinity or repeatedly pause unrelated CPU work.

The safe-resume adapter preserves the original scientific registration and delegates to the existing qualified training factory with only the checkpoint path added. Complete optimizer, scheduler, scaler, RNG, sampler position/ranks, exposure counts and learning-curve state must match. The initial continuation checkpoint receives a hard link so ordinary rolling checkpoint retirement cannot erase its registered input. Preexisting scientific exports must remain byte-identical. No continuation is admitted until the original numerical job has a terminal timeout receipt and a complete safe-stop checkpoint.

A continuation receives a new execution identity and a runtime forecast from the last three observed update rates, with25% time headroom plus300seconds. It is bounded by eight hours and the existing36-hour deadline,24GPU-stage-hour ceiling,240CPU-core-hour ceiling and disk floors. All earlier failed occupancy remains charged. A further failure requires new review. Dependent projection/archive jobs receive explicit successor queue entries; scientific score definitions and update targets remain unchanged.

The next distinguishing observation is the throughput of the same checkpoint after complete state restoration, alongside the independent native3D/atlas stages. A recovery would narrow the runtime problem but would not uniquely identify its cause.

[Affinity evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/audits/live-affinity-probe-v1.json) · [Overlap evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/audits/density-overlap-probe-v1.json) · [Adapter qualification](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/reports/safe-resume-adapter-qualification-v1.json) · [Resource ledger](resource-accounting.md)


## Native-stack and host-counter follow-up

Read-only native sampling of the independent OpenAlex fit collected521samples with no sampling errors. Time was spread across ordinary PyTorch dispatch, CUDA runtime/driver, allocation and observation paths; it did not expose one stuck Python loop. Three-second hardware-counter observations found roughly0.10–0.11instructions per cycle while using one CPU, despite about5.49GHz effective clock and66.9°C CPU temperature. This supports a host-side throughput limit; shared-cache or memory contention is a plausible cause, not an isolated causal result. A six-worker external CPU batch ended and brief recovery began, but a new ten-worker batch started. We therefore do not claim that the contention is cleared. No other owner process was changed. [Stack recording](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/audits/own-process-stack-recording-v2.json) · [Counter evidence](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/audits/host-runtime-counters-v1.json).

The MONET timeout retained326,042successful updates. Its actual continuation is registered under `safe-resume-v2`, with a25,678second bound and the original650,874-update horizon. Version1of the wrapper was never admitted; version2reads the scheduler's actual `returncode` field. [Continuation](/data/latent-basemap/sandbox/universality-capacity-batch2-20261029/registrations/monet-coverage1000000-w1024-d2-s42-safe-resume-v2.json).
