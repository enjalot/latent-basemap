"""Inherited costs, analysis-scope caveats and aggregate-budget guard checks."""
from .common import *
from .jobs import spec,enqueue
from .substrate import DATASETS
import sys,time,copy
REG=ROOT/'registrations/method-resource-audit-v1.json'
OUT=ROOT/'reports/method-resource-audit-v1.json'

def register():
    immutable(REG,dict(status='registered',experiment_id='BDS-R2-method-resource-audit-v1',created_utc=now(),campaign=bind(ROOT/'campaign.json'),source=bind(__file__),
      purpose='Record inherited graph/model construction separately, verify originalclock/aggregatecaps, and make analysis-family limitations explicit before scientific readout. No new fitting or change to any registered margin,gate,rosteroroutcome.',
      multiplicity='Teacher<=10scalarprimarytests per dataset is conservative. Propagation registry says10tests but two learnedlevels createup to20nominal scalar endpoints (16 nonzero contrasts); serving registry says12 but two widths×4contrasts×2qualitymetrics create16tests. Preserve original99.5%/99.5833%gate calculations exactly. Do not label those as controlling the entirelargerfamily. Supply clearlylabeled supplementary99.75%propagation/99.6875%serving intervals; these are robustness descriptions, not replacementgates or retroactivepromotion. No family-wide positive claim rests only on the understatedmultiplicity.',
      units='teacher-profile total_teacher_fit_cpu_seconds sums percontext elapsedworker-fit intervals, not measuredOSCPU. Treat it as worker-wallseconds despitelegacyfieldname. Resource ledgeruses schedulerOSCPU/conservativefailedcharges. Serving initiallatenciesare co-runobservations; balancedlatencyreceipt providespairedqueryuncertainty. Training-query CIs use rowIDs unless completefamilylabels exist; publicdevandgrowth use actualidentitycomponents.',
      limits='Phase1 finalcharges remain included; round2caps are originalcap minusphase1CPU/GPUcharges. Combinedretained bytescount bothartifactrounds, bothruntimefolders, docsandexternalmetadataallowance. Original168hdeadlineand156/164hadmissioncutoffs unchanged.',
      forecast=dict(cpu_wall=300,threads=2,host_gib=6,new_disk_gib=.01),stopping='A budgetguard failure blocks furtheradmission pending repair. A method caveat limits inference, not a technique-familyrejection.'))
    enqueue(spec('20-method-resource-audit',MODULE+'.method_audit',['run'],threads=2,memory=6,seconds=300,disk=.01,outputs=[OUT],card='shared',experiment='BDS-R2-method-resource-audit-v1',registration=REG,sources=[__file__,Path(__file__).with_name('scheduler.py'),Path(__file__).with_name('common.py')]),[dict(path=str(ROOT/'data'/ds/'audit.json'),status='complete') for ds in DATASETS])

def run():
    from . import scheduler
    started=time.monotonic();c=read(ROOT/'campaign.json');phase=read(checked(c['phase1_contract']));closure=read(checked(c['phase1_closure']));assert c['deadline_utc']==phase['deadline_utc'];assert c['start_utc']==phase['start_utc'];assert c['new_fit_cutoff_utc']==phase['new_fit_cutoff_utc'];assert c['new_work_cutoff_utc']==phase['new_work_cutoff_utc']
    for key in ['cpu_core_hours','gpu_stage_hours']:assert abs(c['resources'][key+'_cap']+closure['resources'][key]-phase['resources'][key+'_cap'])<1e-10
    assert c['resources']['new_disk_bytes_cap']==35*GIB;used=scheduler.campaign_disk_used(ROOT);assert used>=scheduler.disk_used(ROOT.parent);assert used<35*GIB
    guards=[];totals=scheduler.expenditure(ROOT);base=copy.deepcopy(totals);old=scheduler.expenditure
    try:
        for name,axis,cap in [('cpu',0,c['resources']['cpu_core_hours_cap']),('gpu',1,c['resources']['gpu_stage_hours_cap'])]:
            mock=copy.deepcopy(base);mock['all'][axis]=(cap+1)*3600;scheduler.expenditure=lambda *args,**kwargs:mock
            assert scheduler.portfolio_limit(dict(budget_category='followup'),c,ROOT,[])=='portfolio budget: all';guards.append(name+'_aggregate_charge_guard')
    finally:scheduler.expenditure=old
    olddisk=scheduler.campaign_disk_used
    try:
        scheduler.campaign_disk_used=lambda *args:36*GIB;candidate=dict(threads=1,memory_gib=.1,disk_gib=0,seconds=1,gpu=False,is_fit=False,budget_category='followup',card='shared');reason=scheduler.limits(candidate,c,ROOT,[]);assert reason=='campaign disk budget',reason;guards.append('combined35GiB_guard')
    finally:scheduler.campaign_disk_used=olddisk
    candidate=dict(threads=1,memory_gib=.1,disk_gib=0,seconds=1e8,gpu=False,is_fit=False,budget_category='followup',card='shared');# Budget or deadline must refuse an overrun reservation.
    assert scheduler.limits(candidate,c,ROOT,[]) is not None;guards.append('oversized_reservation_refused')
    inherited={}
    for ds in DATASETS:
        a=read(ROOT/'data'/ds/'audit.json');fit=read(checked(a['parent_fit']));spec0=read(checked(a['parent_spec']));two=read(checked(a['full_edges_receipt']));four=read(checked(read(ROOT/'registrations/growth-preparation-v1.json')['graphs'][ds]));entry=dict(native_model=a['parent_model'],native_fit=a['parent_fit'],native_fit_elapsed_seconds=fit.get('elapsed_seconds'),native_optimizer_fit_seconds=fit.get('fit_seconds'),source_manifest=a['manifest'],two_m_fuzzy_receipt=a['full_edges_receipt'],two_m_fuzzy_elapsed_seconds=two.get('elapsed_seconds'),four_m_fuzzy_receipt=read(ROOT/'registrations/growth-preparation-v1.json')['graphs'][ds],four_m_fuzzy_elapsed_seconds=four.get('elapsed_seconds'),source_embedding_cost='Inherited; exactoriginalembeddingcomputechargeunavailableinthiscampaign. Existingverifiedsource-storereceiptsretained; not counted as free newconstruction.')
        if ds!='openalex-denseon':
            path=SCALE48/'benchmarks'/ds/'4m/graph/graph_receipt.json';g=read(path);entry['four_m_graph']=bind(path);entry['four_m_graph_elapsed_seconds']=g.get('elapsed_seconds');entry['four_m_graph_resource_receipt']=g.get('resource');entry['graph_quality_receipt']=g.get('exact_sample_audit');entry['graph_backend_limitation']=g.get('limitation',g.get('graph_backend_differs_from_smaller_scale'))
        else:entry['four_m_graph_inheritance']=closure['resources']['inherited']
        inherited[ds]=entry
    immutable(OUT,dict(status='complete',experiment_id='BDS-R2-method-resource-audit-v1',registration=bind(REG),guard_checks=guards,original_clock_unchanged=True,phase1_charge_addition_verified=True,combined_retained_bytes=used,inherited_dependencies=inherited,interpretation=read(REG)['multiplicity'],units=read(REG)['units'],elapsed_seconds=time.monotonic()-started,completed_utc=now()))

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
