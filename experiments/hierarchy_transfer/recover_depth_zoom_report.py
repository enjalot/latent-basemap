"""Recover completed figures after an artifact-size guard, preserving failure."""
import csv
import os
from pathlib import Path
import time
from common import H, guard, read, write, sha, now
from audit_final_fresh_campaign import Audit
from depth_wide_math import allocated


def run():
    tick=time.monotonic();out=Path(os.environ['TRANSFER_OUT']);a=Audit();guard()
    amendment_path=H/'campaign-closeout-resource-amendment-v1.json';a.bind(amendment_path)
    amendment=read(amendment_path);prior=H/'depth-zoom-curve-report-v1'
    a.bind(prior/'terminal.json',amendment['failed_curve_report']['terminal_sha256'])
    assert read(prior/'terminal.json')['status']=='failed_or_interrupted'
    root,summary,_=a.stage('depth-zoom-curve-audit-v1')
    records=read(prior/'figure-source-rows.json')
    counts={}
    identity=lambda row:tuple((k,str(v)) for k,v in sorted(row.items()))
    for field,filename,expected in [('means','all-map-means.csv',1152),('contrasts','all-descriptive-contrasts.csv',1536),
                                     ('population_fraction_responses','population-fraction-comparisons.csv',576)]:
        rows=list(csv.DictReader(open(root/filename)))
        assert len(rows)==len(records[field])==expected
        assert sorted(map(identity,rows))==sorted(map(identity,records[field]))
        counts[field]=expected
    figures={};assets=amendment['curve_report_recovery']['assets']
    assert len([p for p in assets if p.endswith('.png')])==5
    for path,digest in assets.items():
        a.bind(path,digest);source=Path(path)
        if source.name=='bindings.json':continue
        target=out/source.name;os.link(source,target);assert sha(target)==digest
        if source.suffix in ['.png','.svg']:figures[source.name]=digest
    for path,digest in read(prior/'bindings.json').items():a.bind(path,digest)
    write(out/'bindings.json',a.bindings)
    used=allocated([p for p in H.glob('depth-zoom-curve-*') if p.is_dir()])
    assert used<amendment['curve_report_recovery']['artifact_cap_GiB']*2**30
    write(out/'summary.json',dict(status='complete',utc=now(),seconds=time.monotonic()-tick,
        descriptive_mean_rows=1152,descriptive_contrast_rows=1536,population_fraction_comparisons=576,
        all_individual_loss_rows_displayed=1536,figures=figures,
        files={'figure-source-rows.json':sha(out/'figure-source-rows.json')},
        bindings_sha256=sha(out/'bindings.json'),verified_bindings=len(a.bindings),artifact_bytes=used,
        recovered_failed_report=str(prior),resource_amendment_sha256=sha(amendment_path),
        no_new_inference_or_selection=True,all_source_rows_revalidated=True,figures_unchanged=True,
        scope='Operational recovery after0.03GiB artifact guard. All completed figures preserved as hard links; failure retained. New0.035GiB allowance stays inside80GiB campaign cap. Visual review required.'))


if __name__=='__main__':run()
