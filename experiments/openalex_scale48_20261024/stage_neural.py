"""Bind exact source support and corrected common recipe before neural admission."""
from .common import *
import sys


def run(template,output):
    from experiments.benchmark_20261019.native_fit import audit_spec_contract
    from experiments.benchmark_20261019.parametric_fit import champion_config,directory_sha
    spec=read(template)
    assert not {'updates','model_seed','sampler_seed','resume_from'} & spec.keys()
    role=audit_spec_contract(spec)
    edge=read(spec['edges_receipt_path'])
    assert edge['status']=='complete' and edge['rows']==spec['roles']['train']['rows']==4000000
    assert edge['source_manifest_id']==spec['role_manifest_id']
    assert edge['role_identity']['ordered_ids_sha256']==role['role_id_manifest_sha256']['train']
    assert edge['role_identity']['store_rows_sha256']==role['role_store_rows_manifest_sha256']['train']
    assert bind(spec['edges_path'])=={k:edge['edges'][k] for k in ['path','sha256']}
    source=spec['inputs'].get('source_vector_store_manifest',{})
    dimension=source.get('shape',[None,768])[1]
    recipe=champion_config(4000000,edge['edge_count'],spec['dimension'],dimension,seed=42)
    exemplar=read(RANK/'reports/oa-4000000-N2-common-v3-admission.json')['resolved_recipe']
    ignored={'n_components','n_epochs','total_steps_estimate','rankneg_window'}
    assert {k:v for k,v in recipe['kwargs'].items() if k not in ignored}=={k:v for k,v in exemplar['kwargs'].items() if k not in ignored}
    assert directory_sha(Path(spec['umap_vendor_site']))==spec['umap_vendor_site_sha256']
    spec['expected_horizon_updates']=recipe['horizon_updates']
    spec['checkpoint_every_epochs']=recipe['n_epochs']
    spec['verbose']=True
    immutable(output,spec)
    write(Path(output).with_suffix('.admission.json'),dict(status='passed',spec=bind(output),template=bind(template),
        role_audit=role,recipe=recipe,edge_receipt=bind(spec['edges_receipt_path']),
        common_constructor_matches_corrected_openalex=True,source=bind(Path(__file__)),completed_utc=now()))


if __name__=='__main__':run(*sys.argv[1:])
