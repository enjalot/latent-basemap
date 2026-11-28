"""Additive source-universe adapter; qualified direct-distance arithmetic unchanged."""
from .common import *
from .public_source import Source, ReferenceView
from .density_source_audit import component_radii, choose
import numpy as np
import time
import sys

def run(path):
    start=time.monotonic();sp=Path(path);source_receipt=read(sp)
    assert source_receipt['status']=='complete'
    rp=ROOT/'registrations/density-source-boundary-nested-extension-v1.json';reg=read(rp)
    assert str(sp) in reg['source_universes'] and reg['core']==bind(Path(__file__))
    qual=read(reg['qualification']['path']);assert qual['status']=='passed' and qual['core']==reg['numerical_core']
    assert bind(reg['numerical_core']['path'])==reg['numerical_core']
    for key in ['ids','radii']:
        assert bind(source_receipt[key]['path'])==source_receipt[key]
    pool=np.load(source_receipt['ids']['path']);hd=np.load(source_receipt['radii']['path'])
    selected=choose(pool,hd,reg['epsilons'],reg['seed']);anchors=pool[selected]
    source=Source(source_receipt['dataset'])
    assert source.record['role_manifest']==source_receipt['role_manifest']
    view=ReferenceView(source,source_receipt['role'],source_receipt['reference_count'])
    direct=component_radii(view,anchors,threads=4);source.close()
    error=abs(direct-hd[selected]);passed=bool(np.max(error)<=reg['absolute_tolerance'])
    epsilon=[]
    for value in reg['epsilons']:
        old=hd[selected]>value;new=direct>value
        epsilon.append(dict(epsilon=value,agreements=int((old==new).sum()),
            disagreements=[dict(anchor=int(anchors[i]),reported=float(hd[selected[i]]),
                                direct=float(direct[i])) for i in np.flatnonzero(old!=new)]))
    report=dict(status='complete',source_universe=bind(sp),registration=bind(rp),qualification=reg['qualification'],
        dataset=source_receipt['dataset'],role=source_receipt['role'],reference_count=source_receipt['reference_count'],
        anchors=anchors.tolist(),pool_positions=selected.tolist(),reported_radii=hd[selected].tolist(),
        direct_radii=direct.tolist(),absolute_errors=error.tolist(),maximum_absolute_error=float(error.max()),
        numerical_tolerance_passed=passed,epsilon_eligibility=epsilon,
        all_audited_epsilon_masks_identical=all(not e['disagreements'] for e in epsilon),
        interpretation='Source-only selection targets radius extremes and all registered exclusion thresholds, plus seeded random anchors. Exhaustive CPU component distances have no cosine candidate preselection. This is a targeted witness audit,not proof over every10000anchor. Small FP32 reduction differences are recorded explicitly; any eligibility discrepancy needs review.',
        source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now())
    out=ROOT/'reports/density-source-audits'/source_receipt['dataset']/(sp.parent.name+'.json')
    write(out,report)
    print('DENSITY SOURCE BOUNDARY AUDIT',source_receipt['dataset'],sp.parent.name,len(anchors),error.max(),
          report['all_audited_epsilon_masks_identical'],flush=True)
    assert passed, 'Source-radius candidate reduction disagrees with direct full-source search'



if __name__=='__main__':run(sys.argv[1])
