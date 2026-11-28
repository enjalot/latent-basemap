"""Decouple already-qualified CPU visibility scores from new GPU placement tests."""
from .common import *
from . import window_mechanism as study, finer_full_population, finer_exclusion,capacity_dimension
from .jobs import enqueue
from .scheduler_v3 import admission_lock,campaign_disk_used
from .operational import contract
import copy,shutil,resource,sys

REG=ROOT/'registrations/operations-window-mechanism-cpu-visibility-v2.json'
OUT=ROOT/'audits/window-mechanism-cpu-visibility-enrollment-v2.json'


def register():
    start=resource.getrusage(resource.RUSAGE_SELF);assert not REG.exists();r=study.registry();qualifications=[bind(finer_full_population.QUAL),bind(finer_exclusion.QUAL)]
    for b in qualifications:assert read(checked(b))['status']=='passed'
    with admission_lock(ROOT):
        old_ids=[];mapping={};records=[]
        for ds in ('openalex','monet'):
            old_ids.extend([f'61-window-mechanism-02-attempt-{ds}-1000000-visibility',f'61-window-mechanism-03-compare-{ds}'])
        for old in old_ids:mapping[old]=old+'-cpu-qualified-v2'
        for old in old_ids:
            assert not (ROOT/'jobs'/old).exists(),f'Already launched: {old}'
            p=ROOT/'queue'/(old+'.json');q=read(p);s=read(checked(q['spec']));assert s['registration']==bind(study.REG) and s['gpu'] is False
            assert s['argv'][2]==MODULE+'.window_mechanism' and s['argv'][3] in ('attempt','compare')
            assert not any(Path(p).exists() for p in s['expected_outputs'])
            assert not (ROOT/'retired-queue'/p.name).exists()
            d=copy.deepcopy(s);d.update(id=mapping[old],source_bindings=[*s['source_bindings'],bind(__file__)])
            deps=[];removed=[]
            for dep in q['dependencies']:
                if dep['path']==str(study.QUAL):
                    assert s['argv'][3]=='attempt' and s['argv'][-1]=='visibility';removed.append(dep);continue
                replacement=next((new for previous,new in mapping.items() if dep['path']==str(ROOT/'jobs'/previous/'receipt.json')),None)
                deps.append(dict(dep,path=str(ROOT/'jobs'/replacement/'receipt.json')) if replacement else dep)
            if s['argv'][3]=='attempt':
                assert len(removed)==1
                deps += [dict(path=b['path'],sha256=b['sha256'],status='passed') for b in qualifications]
            records.append(dict(original_queue=bind(p),original_spec=q['spec'],original_id=old,new_spec=d,dependencies=deps,removed_dependencies=removed))
        f=capacity_dimension.forecast([]);actual=campaign_disk_used(ROOT)/GIB;pending=[read(checked(read(p)['spec'])) for p in (ROOT/'queue').glob('*.json') if not (ROOT/'jobs'/p.stem/'receipt.json').exists()];peak=actual+sum(j['disk_gib'] for j in pending)+.002+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60 and shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+sum(j['seconds']+20 for j in pending)<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',created_utc=now(),experiment_id='UC-B2-H26-cpu-visibility-execution-v2',source=bind(__file__),scientific_registration=bind(study.REG),qualifications=qualifications,replacements=records,forecast=f,
            reason='H26visibility-only CPU scores use existing H20coordinates and already-qualified64owner exactranking. They do not use the new restricted-anchor placement. The originalshared GPUqualification dependency needlessly delayedthese independentCPUreadouts behind H27fullprojection.',
            change='Retireonlytwo unlaunchedvisibility score specs andtwo unlauncheddependentcompare specs. Numericalargv, sources, inputs, outputs, bounds andscientificregistration stayunchanged. Visibility dependsonexistingpassed64owner rank andgain/loss qualification; Cnewplacement stillrequiresoriginalH26GPUqualification. CompareonlyrewiresitsoldBreceipt. EntireCPUrosterreplacedbefore anynewH26outcome.',
            unchanged='No scientific hypothesis/recipe/gate/role/output change, no numericalretry. Bothdatasets retained. Originalqueue records andspecs remainauditable. ExistingH25retirement consumerreview remainsvalid: runtime/inputpayloadsunchanged andnoH24fullprojectionreads.',
            accounting='Same fourCPUstagebounds replaced one-for-one; originalunstarted stages incur no scientific charge. Preparation charged separately. Admissionbarrier prevents partial enrollment fromexecuting.'))
        for item in records:
            old=item['original_id'];p=ROOT/'queue'/(old+'.json');assert bind(p)==item['original_queue'];os.replace(p,ROOT/'retired-queue'/p.name)
            d=dict(item['new_spec'],execution_registration=bind(REG));enqueue(d,[dict(path=str(OUT),status='complete'),*item['dependencies']])
        immutable(OUT,dict(status='complete',registration=bind(REG),replacements=[dict(old=x['original_id'],new=x['new_spec']['id']) for x in records],scientific_registration_unchanged=True,numerical_argv_bounds_outputs_unchanged=True,created_utc=now()))
    u=resource.getrusage(resource.RUSAGE_SELF);immutable(ROOT/'accounting/window-mechanism-cpu-execution-v2.json',dict(card='U8',category='preparation',cpu_seconds=max(10.,u.ru_utime+u.ru_stime-start.ru_utime-start.ru_stime+1),gpu_stage_seconds=0.,created_utc=now(),scope='Prospective unstartedqueue dependency separation; no numericalcomputation or retry.'))
    print(json.dumps(dict(registration=bind(REG),replacements=read(OUT)['replacements'],forecast=f,storage_bound=peak),indent=2))


if __name__=='__main__':globals()[sys.argv[1]]()
