"""JSON task entry point; all campaign paths are supplied by the caller."""
from pathlib import Path
import sys,time
from .io import read,write,setup,bind

def main():
    spec=read(sys.argv[1]);root=Path(spec['root']);roster=read(spec['roster']);tick=time.monotonic()
    if spec.get('gpu',False):raise RuntimeError('GPU operations have not been admitted in this release')
    setup(False)
    from . import measurement,reports,verification,projection,trials,forecast,evidence,routing,diagnostics,existing,relations,alignment,figures,catalog,anchors,request_profile
    operations={name:trials for name in ['score_fit','verify_fit','verify_pairs','verify_target','trial_report']}
    operations.update({name:verification for name in ['verify_measurement','authenticate_measurement']})
    operations.update(coordinate_generalization=diagnostics,verify_routing=routing,
                      export_global=existing,verify_export=existing,
                      prepare_alignment=alignment,verify_alignment=alignment,
                      prepare_anchor=anchors,verify_anchor=anchors,
                      cpu_request_profile=request_profile,
                      coarse_comparison=figures,
                      persistence_inventory=catalog,
                      verify_query_pairs=relations,relation_diagnostic=relations,
                      scalar_packet=evidence,cost_report=forecast,
                      prepare_target=projection,measurement_report=reports)
    module=operations.get(spec['operation'],measurement)
    getattr(module,spec['operation'])(root,roster,spec)
    write(root/'results'/f'{spec["id"]}.json',dict(status='complete',wall_seconds=time.monotonic()-tick,spec=spec,source=bind(__file__)))
if __name__=='__main__':main()
