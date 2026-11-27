"""One stable entry page organized around questions and actual completion."""
from .common import *
from zoneinfo import ZoneInfo


def refresh():
    progress=read(ROOT/'progress.json');closed=progress.get('status')=='batch_closed'
    fits=[(p.parent.name,read(p)) for p in (SECONDARY/'fits').glob('*/fit.json')]
    initial=sum('-d2-' in name and '-w4096-' not in name and r.get('successful_updates')==650874 for name,r in fits)
    dimension=sum('-d16-' in name and r.get('successful_updates')==650874 for name,r in fits)
    large=sum('-w4096-' in name and r.get('successful_updates')==323102 for name,r in fits)
    density=len(list((ROOT/'density-scores').glob('*.json')));native=len(list((ROOT/'native-scores').glob('*.json')))
    stamp=datetime.now(ZoneInfo('America/New_York')).strftime('%B %d, %Y, %-I:%M %p %Z')
    lines=['# Basemap Universality and Capacity','',
        '[Scientific conclusions](findings.md) · [Daily learning digests](daily-digests.md) · [Full research report](report.md)','',
        ('**First batch closed:**' if closed else '**First batch active:**')+' October 27, 9:03 p.m. to October 29, 9:03 a.m. Eastern (October 28 01:03–October 29 13:03 UTC). The owner authorized 36 hours of progress, followed by a check-in and a separately scheduled next batch. This is partial execution of the larger plan.','',
        f'Completion at {stamp}: **{initial}/8 initial full-horizon 2D fits**, **{large}/2 large-width Wshort stages**, and **{dimension}/2 native16D full fits**. The large Wshort stages do not complete their common long horizon. There are {density} completed 2D density profiles and {native}/2 reusable native-UMAP baseline profiles. Pending and resource-limited comparisons remain unresolved.','',
        'The batch tests OpenAlex DenseOn 768 and MONET DINO PCA-768 using existing embeddings. Its core crosses 1M/4M training support with small/medium networks on a common 650,874-successful-update schedule. Larger networks use a registered common-schedule prefix; the independent 16D controls retain the small body and 4M support. Qualified source graphs, frozen family roles and exact evaluation contracts are shared where scientifically appropriate.','',
        'Results separate validity, mechanisms, practical utility and promotion. Mean quality, tails, candidate budgets, source coverage, movement, density and costs remain visible. This exploratory batch does not assess promotion; confirmation stays sealed. One training stream and seed do not establish universality or fit robustness.','',
        '| Scientific question | Reports and evidence |','|---|---|',
        '| What changes with capacity, support and optimization? | [Paired comparisons](comparison-report.md) · [Quality and cost](quality-cost-report.md) · [Capacity table](capacity-table.csv) · [Fitted/unseen gaps](fitted-unseen-report.md) · [Negative-window pilot](window-report.md) |',
        '| Which effects survive catalog growth? | [Density profiles](density-report.md) · [Paired density effects](density-paired-report.md) · [Native16D density](dimension-density-report.md) |',
        '| Where do width and dimension help? | [Source-stratified interventions](geometry-conditioned-report.md) · [Local source dimension](local-dimension-report.md) · [Support distance](support-distance-report.md) |',
        '| Which populations are poorly served? | [Cohorts and examples](cohort-report.md) · [Reserved-block source composition](source-block-report.md) |',
        '| Do models preserve the same structure? | [Multiscale preservation](multiscale-report.md) · [Global movement](geometry-report.md) · [Regional movement](regional-geometry-report.md) · [Error agreement](error-agreement-report.md) |',
        '| What explains changing learning curves or collapsed points? | [Loss and map scale](loss-diagnostic-report.md) · [Graph versus coarse targets](locality-loss-report.md) · [Representation and arithmetic](representation-report.md) · [Coordinate collisions](collision-diagnostic-report.md) |',
        '| Can we warn about failures affordably? | [Original warning recipes](reliability-report.md) · [Exact support distance](support-reliability-report.md) · [Approximate lookup](approx-support-report.md) · [Map disagreement and calibration](disagreement-report.md) |',
        '| What can fitted and reusable native layouts attain? | [Small fitted-panel geometry](free-panel-report.md) · [UMAP insertion baseline](native-baseline-report.md) |','',
        '[Hypotheses and follow-ups](register.md) · [Dated learning journal](journal.md) · [Full-plan coverage](plan-coverage.md) · [Open questions and next-batch cost basis](open-questions.md)','',
        '[Operations](operations.md) · [Measured usage, charges and reservations](resource-accounting.md) · [Evidence manifest](evidence/manifest.json) · [Integrity audit](evidence-audit.md)','',
        'Local ceilings: 34 GPU-stage hours, 864 CPU-core hours and 20 GiB new physical storage, with 60 GiB free on each data volume. Preparation, failures, construction, evaluation and reporting count; upstream inherited costs remain separate. '+('Campaign execution and periodic reporting are stopped; no next batch is authorized.' if closed else 'Durable systemd execution and reporting continue independently of the chat session. New work must fit the earlier completion cutoffs and the fixed 36-hour deadline.'),'',
        '[Original plan](../../../guides/plan-basemap-universality-capacity-20261027.md) · [Handoff](../../../guides/handoff-basemap-universality-capacity-20261027.md) · [Closed predecessor](../basemap-design-space/round2/README.md)','',
        'Runtime: `gsv:/home/enjalot/code/latent-basemap/experiments/universality_capacity_20261028/`. Artifacts: `gsv:/data2/latent-basemap-research/universality-capacity-20261028/` and `gsv:/data/latent-basemap/sandbox/universality-capacity-20261028/`.']
    (DOCS/'README.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':refresh()
