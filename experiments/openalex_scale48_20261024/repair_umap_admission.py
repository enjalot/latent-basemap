"""Retain failed attempts and revise pre-execution UMAP path/resource bindings."""
from .common import *
from .stage_benchmarks import job
import copy


def run():
    failure=ROOT/'jobs/bench4m-jina-fineweb-en-U2-d/receipt.json'
    f=read(failure)
    assert f['status']=='failed' and f['reason']=='job memory cap exceeded'
    entries=[]
    for sp in sorted((ROOT/'benchmarks').glob('*/4m/specs/U2-*.json')):
        if sp.name not in ['U2-d.json','U2-n60.json']:continue
        ds=sp.parts[-4];method=sp.stem;root=sp.parent.parent
        oldid='bench4m-'+ds+'-'+method
        oldjob=ROOT/'specs'/(oldid+'.job.json');old=read(oldjob)
        state=ROOT/'jobs'/oldid/'state.json'
        assert not state.exists() or read(ROOT/'jobs'/oldid/'receipt.json')['status']=='failed'
        if (root/method).exists():
            assert not list((root/method).iterdir()), 'preserve any existing fit artifacts'
            assert ds=='jina-fineweb-en' and method=='U2-d'
            (root/method).rename(root/(method+'.failed-v1-empty-directory'))
        immutable(ROOT/'queue-cancelled'/(oldid+'.json'),dict(reason='Fresh successor preserves recipe with measured memory allowance and flat output binding.',successor=oldid+'-admission-v2'))
        s=read(sp);old_output=s['output_dir'];s['output_dir']=str(root/method)
        fresh=sp.with_name(method+'.admission-v2.json');immutable(fresh,s)
        contract=copy.deepcopy(read(sp.with_name(method+'.runtime.json')))
        contract.update(fit_spec_path=str(fresh),fit_spec_sha256=sha(fresh),runtime_receipt_path=str(root/'runtime'/(method+'-admission-v2-receipt.json')))
        cp=sp.with_name(method+'.admission-v2.runtime.json');immutable(cp,contract)
        ident=oldid+'-admission-v2';q=read(ROOT/'queue'/(oldid+'.json'))
        args=list(old['argv']);args[-2:]=[str(cp),str(fresh)]
        memory=80 if ds=='monet-dino-full' else 64
        job(ident,args,fit=True,seconds=old['seconds'],threads=4,memory=memory,disk=old['disk_gib'],
            outputs=[root/method/'receipt.json',contract['runtime_receipt_path']],dependencies=q['dependencies'],priority=q['priority'],env=old['env'])
        reviewid=oldid+'-review';review=read(ROOT/'specs'/(reviewid+'.job.json'))
        assert not (ROOT/'jobs'/reviewid/'state.json').exists()
        immutable(ROOT/'queue-cancelled'/(reviewid+'.json'),dict(reason='Bind independent review to successor fit scheduler receipt.',successor=reviewid+'-admission-v2'))
        args=list(review['argv']);args[args.index('--job')+1]=str(ROOT/'jobs'/ident/'receipt.json')
        job(reviewid+'-admission-v2',args,seconds=600,threads=2,memory=12,disk=.02,outputs=review['expected_outputs'],
            dependencies=[root/method/'receipt.json',ROOT/'jobs'/ident/'receipt.json'],priority=20)
        entries.append(dict(dataset=ds,method=method,previous_job=bind(oldjob),successor_job=bind(ROOT/'specs'/(ident+'.job.json')),
            fit_spec=bind(fresh),previous_output=old_output,output=s['output_dir'],memory_gib=memory,
            numerical_recipe_changed=False,roles_changed=False,source_graph_changed=False))
    immutable(ROOT/'registrations/umap4m-admission-revision-v2.json',dict(status='registered',entries=entries,
        failure=bind(failure),failure_peak_sampled_rss_gib=f['peak_sampled_rss_bytes']/1024**3,
        reasoning='4M canonical ARPACK uses ncv=2000; a float32 4M-by-2000 basis alone occupies29.8GiB, in addition to source vectors, graph and runtime.64GiB non-DINO/80GiB full-DINO bounds remain inside88GiB aggregate admission and20GiB host floor. No eigensolver or recipe change.',
        retained_failed_outputs=True,source=bind(Path(__file__)),registered_utc=now()))


if __name__=='__main__':run()
