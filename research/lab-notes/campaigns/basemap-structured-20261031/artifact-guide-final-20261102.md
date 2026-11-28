# Following a finding to its artifacts

Start with the [question-organized report](report.md) and [question register](questions.md). The stable [campaign entry](README.md) links current progress. Numerical assets live on `gsv:/data2/latent-basemap-research/structured-basemap-20261031/`; execution code lives on `gsv:/home/enjalot/code/latent-basemap/experiments/structured_basemap_20261031/`. All originally admitted M3 numerical consumers are complete; their report-inclusive independent signoff and campaign audit are tracked by the final completion record.

A completed finding has a chain of evidence: the question report links an audited completion record; that record binds the scientific registration, independent review and result manifests; each task receipt binds its executed queue specification and result. Result manifests bind model exports, coordinate arrays, per-query profiles, uncertainty, exposure and application measurements. Paths identify the files, while SHA-256 bindings identify their exact versions. A checkpoint or successful process exit alone does not establish a completed scientific comparison.

The [durable state](/data2/latent-basemap-research/structured-basemap-20261031/state.json) indexes `initial_family_completions`, `initial_family_dispositions`, `mandatory_completions` and `selected_depth_completions`. P2 has an explicit resource-limited disposition. M3 now has a [complete original-roster evidence record](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-original-roster-complete-v1.json) and a [full report](experiments/B-M3-complete-findings-20261102.md). Phase A has its separate [controls completion](/data2/latent-basemap-research/structured-basemap-20261031/controls-completion.json) and [scientific/resource review](/data2/latent-basemap-research/structured-basemap-20261031/reviews/controls-completion-review-v1.json).

For example, P3's [OpenAlex paired-fit specification](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/queue/85-p3-stable-openalex-full-pair-v1.json) fixes its worker module, source code hashes, scientific registration, inputs, dependencies, resource limits and output directory. Its [receipt](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/jobs/p3-stable-openalex-full-pair-v1/receipt.json) binds the actual result and measured costs. The [result](/data2/latent-basemap-research/structured-basemap-20261031/phase-b/owner-p3/algebraic/openalex/full-pair-v1/result.json) identifies both arms' exports, event tape, exposure and restart evidence. The separate [P3 completion report](experiments/B-P3-audited-completion-20261102.md) links the full scientific and application analyses.

This read-only command authenticates that example's specification and result, then shows the exact worker invocation recorded by the supervisor and the export identities:

```bash
python3 - <<'PY'
import hashlib
import json
from pathlib import Path

root = Path('/data2/latent-basemap-research/structured-basemap-20261031')
receipt = json.loads((root / 'owner-execution/jobs/p3-stable-openalex-full-pair-v1/receipt.json').read_text())
def load_bound(binding):
    raw = Path(binding['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == binding['sha256']
    return json.loads(raw)
spec = load_bound(receipt['spec'])
result = load_bound(receipt['result'])
print('status:', receipt['status'])
print('worker argv:', ['/home/enjalot/code/latent-basemap/.venv/bin/python',
      '-B', '-m', spec['worker_module'], receipt['spec']['path']])
print('worker cwd: /home/enjalot/code/latent-basemap')
print(json.dumps(result['result']['exports'], indent=2))
PY
```

The recorded invocation is provenance, not a new execution request. Production launches use the durable queue and resource supervisor; a new numerical attempt needs a distinct immutable specification and output directory within its admission. The task's `launch.json`, `state.json` and `stdout.log` sit beside its receipt. The queue specification identifies the bound implementation and execution limits; qualification results record the numerical environment, and the scientific registration supplies the original events, loss, schedule, populations, gates and arithmetic. [Owner execution policy](process-update-20261101.md) governs repair and continuation.

When inspecting quality, keep the profile's query/reference IDs, families, source-truth identity, map dimension, eligibility and budget rule together. Absolute recall, coverage, conditional recall, zero tails and inverse budgets answer different questions. Pointwise descriptive intervals and adjusted decision intervals have different scopes. Complete tie sets belong to scientific fractional recall; operational stable-ID top-B results are separately labeled. M3 uses its explicitly registered ordered-FP64 source truth, which cannot be substituted with P3's inherited FP32-cosine truth.

For serving, follow the measured release's canonical input boundary and model/frame identities. Some releases return an overview and named local coordinates; others return one global 3D map. Internal 32D or larger fields do not become displayed maps by implication. Model placement, reference indexes, payload encoding, raw-source/PCA work and fresh-process startup have separate cost records. File unions exclude components explicitly outside their stated scope, such as a full framework installation or uncontrolled OS cache.

Resource receipts charge failed numerical attempts as well as successful tasks. `ROOT/accounting/` adds measured metadata and review costs once; inherited work and unmeasured external benchmark holds remain separate. [Resources](resources.md) and the [live queue](/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/status.json) distinguish settled spending from active work. Retired repeatable indexes or scratch have explicit dispositions in their result/retirement records; a retained inference model does not imply that an optimizer continuation still exists. The [retirement index](/data2/latent-basemap-research/structured-basemap-20261031/retirement/manifest.json) and per-task records preserve that distinction.


The [final scientific synthesis](final-synthesis-20261102.md), [quiescent resource snapshot](closeout-final-20261102.md), and final independent audit are the current closeout entry points. The numerical controller/periodic brief timer are inactive. All source-bound code and model/coordinate/consumer identities remain immutable; final administrative deltas follow the resource snapshot. Two failed M3-v1 repeatable indexes (82,875,376 bytes total) were retired after the repaired complete application consumers, with hashes and failure receipts preserved in `/data2/latent-basemap-research/structured-basemap-20261031/owner-execution/reports/m3-failed-index-scratch-retirement-complete-v1.json`. This retirement does not remove reused uncertainty-v1 marginal distributions.
