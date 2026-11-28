"""Unbound operational summary, separate from scientific study counts."""
from .common import *


def refresh():
    path=ROOT/'reports/operational-work-profile-v1.json'
    if not path.exists():return
    r=read(path);u=r['sampled_utilization']
    lines=['# Where the batch time went','',
        'The numerical roster is terminal. Job counts include construction, qualification, scoring, compatibility repairs and resumed attempts; they are not independent scientific experiments. The original plan remains only partly investigated.','',
        '| Execution role | Attempt receipts | GPU-stage hours | Charged CPU-core hours |','|---|---:|---:|---:|']
    for name,a in r['categories'].items():
        lines.append(f'| {name} | {a["stages"]:,} | {a["gpu_seconds"]/3600:.3f} | {a["charged_cpu_seconds"]/3600:.3f} |')
    lines += ['',
        'Preparation, controller/reporting and closeout allowances are additional CPU charges in the [full ledger](resource-accounting.md). Existing first-batch training, embeddings and preprocessing remain inherited, not free new computation. The eight completed global-fit manifests are distinct from the local function-bank fits and native layouts.','',
        f'**{len(r["failed_attempts"])} attempts ended with failed execution status**, charging **{r["failed_status_gpu_hours"]:.3f} GPU-stage hours and{r["failed_status_charged_cpu_hours"]:.3f} CPU-core hours**. This includes useful prefix state later resumed. It is neither140 scientific negatives nor3.394 hours of necessarily discarded work. Failure CPU charges can be conservative full reservations rather than measured consumption. [Every failed attempt, receipt and reason]({path}).','',
        'The three largest GPU failure charges are the two original coverage-fit time limits and one OpenAlex continuation that did not reach its declared successful-update horizon. The horizon checks refused to call an incomplete fit complete. Separately registered recovery preserved the applicable scientific contracts and charged earlier attempts. The lesson for the next batch is to qualify actual successful-update accounting, resume state and source/graph readers before enrolling the full comparison; a loop count is not a successful-update count.','',
        f'**GPU-stage occupancy is23.099 hours.** Across {u["covered_stage_hours"]:.3f} sampled stage hours, the approximate time-weighted **whole-device utilization is{u["approx_time_weighted_device_utilization_pct"]:.1f}%**, from{u["valid_consecutive_pairs"]:,} consecutive valid sample intervals. This interpolates device readings within stages; it does not integrate exact process activity or extrapolate to unsampled edges. Stage occupancy includes preparation and source/CPU work while the GPU lease is held.','',
        'Independent CPU evaluation and GPU execution used separate queues. Admission still enforced aggregate memory, thread, storage, lease and complete-bound limits. Earlier pauses/recoveries are documented in the journal; available logs do not support an exact retrospective idle-hour decomposition by cause.','',
        'The final numerical stage finished around12:54a.m. Eastern. The remaining window to5:13a.m. is used for evidence review, documentation and safe closure. About0.901GPU-stage hours remain below the ceiling; the complete proposed global, sharing and4M-root comparisons each require more than that. The unused balance is not a scientific rejection or a reason to launch a shortened favored arm.','',
        '[Original-plan coverage](plan-progress.md) · [Learning journal](journal.md) · [Artifact preflight]('+str(ROOT/'audits/precloseout-artifact-review-v1.json')+') · [Next-batch bounds](next-batch-proposal-2026-10-31.md).','']
    (DOCS/'work-and-failures.md').write_text('\n'.join(lines))
