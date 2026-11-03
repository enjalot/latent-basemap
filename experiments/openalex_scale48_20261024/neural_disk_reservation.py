"""Audited output reservation for the four unstarted fixed-recipe N2 fits."""
from .common import *
from . import physical_storage
import sys

QUAL=ROOT/'reports/neural-disk-reservation-qualification-v1.json'
REG=ROOT/'registrations/neural-disk-reservation-v1.json'
IDS=['bench4m-minilm-wikipedia-en-N2-memory-v2','bench4m-monet-clip-N2-memory-v2',
     'bench4m-monet-dino-full-N2','bench4m-monet-dino-pca768-N2-memory-v2']
RESERVATION=.5


def effective(spec,entries=None):
    if entries is None:
        if not REG.exists():return spec
        policy=read(REG);assert policy['source']==bind(Path(__file__))
        entries=policy['jobs']
    if spec['id'] not in entries:return spec
    item=entries[spec['id']];assert bind(item['spec']['path'])==item['spec']
    assert spec==read(item['spec']['path']) and spec['disk_gib']==1.5
    assert item['disk_gib']==RESERVATION
    assert bind(item['fit_spec']['path'])==item['fit_spec']
    return dict(spec,disk_gib=item['disk_gib'])


def qualify():
    from experiments.benchmark_20261019 import parametric_fit as runner
    from basemap.pumap.parametric_umap.models.mlp import ResidualBottleneckMLP
    import torch
    torch.set_num_threads(1)
    jobs={};witnesses=[]
    for ident in IDS:
        jp=ROOT/'specs'/(ident+'.job.json');s=read(jp);fp=Path(s['argv'][-1]);f=read(fp)
        state=ROOT/'jobs'/ident/'state.json'
        assert not state.exists() or read(state)['status']=='deferred'
        assert s['disk_gib']==1.5 and s['gpu'] and s['is_fit']
        assert s['argv'][1]==str(Path(runner.__file__)) and f['dimension']==2
        assert set(f['roles'])=={'train','dev_queries','ref_heldout','projection'}
        n=int(f['roles']['train']['rows']);assert n==4000000
        dim=f['inputs']['source_vector_store_manifest']['shape'][1]
        edge=read(f['edges_receipt_path'])['edge_count'];recipe=runner.champion_config(n,edge,2,dim)
        k=recipe['kwargs'];assert k['architecture']=='residual_bottleneck'
        # Checkpoint guard uses the zero-based epoch index, before that epoch.
        assert f['checkpoint_every_epochs']>=recipe['n_epochs']
        assert not list((Path(f['output_dir'])/'checkpoints').glob('*.pt'))
        model=ResidualBottleneckMLP(input_dim=dim,hidden_dim=k['hidden_dim'],output_dim=2,
            num_layers=k['n_layers'],neck_fraction=k.get('neck_fraction',.75))
        tensors=sum(t.numel()*t.element_size() for t in model.state_dict().values());del model
        assert tensors<64*1024**2
        coords=sum(int(r['rows'])*2*4+4096 for r in f['roles'].values())
        # Full model serialization gets128MiB; metadata/log/controller material
        # gets64MiB. No epoch checkpoints or snapshots are requested by runner.
        envelope=coords+128*1024**2+64*1024**2
        assert envelope<RESERVATION*1024**3
        jobs[ident]=dict(spec=bind(jp),fit_spec=bind(fp),disk_gib=RESERVATION)
        changed=effective(s,jobs);assert {k for k in s if s[k]!=changed[k]}=={'disk_gib'}
        assert effective(dict(s,id='not-admitted'),jobs)['disk_gib']==1.5
        try:effective(dict(s,seconds=s['seconds']+1),jobs)
        except AssertionError:pass
        else:raise AssertionError('Changed numerical/execution spec accepted')
        witnesses.append(dict(id=ident,input_dimension=dim,coordinate_file_bytes_with_header_allowance=coords,
            model_state_tensor_bytes=tensors,model_serialization_allowance_bytes=128*1024**2,
            metadata_and_logs_allowance_bytes=64*1024**2,output_envelope_bytes=envelope,
            checkpoint_interval=f['checkpoint_every_epochs'],training_epochs=recipe['n_epochs']))
    completed=[]
    for p in sorted((ROOT/'benchmarks').glob('*/4m/N[23]/complete.json')):
        review=p.with_name('review.json')
        if not review.exists() or read(review)['status']!='passed':continue
        r=read(p);size=physical_storage.allocation(p.parent)['unique_allocated_bytes']
        assert size<RESERVATION*1024**3
        completed.append(dict(complete=bind(p),review=bind(review),allocated_bytes=size))
    assert len(completed)>=3
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),jobs=jobs,future_output_envelopes=witnesses,
        completed_fit_replays=completed,runner=bind(runner.__file__),
        model_core=bind(REPO/'basemap/pumap/parametric_umap/core.py'),
        architecture=bind(REPO/'basemap/pumap/parametric_umap/models/mlp.py'),
        only_effective_disk_reservation_changes=True,original_job_specs_and_numerical_recipes_unchanged=True,
        global_110GiB_cap_and_free_space_floors_unchanged=True,completed_utc=now()))
    print('N2 disk reservation qualified for four fixed output envelopes and',len(completed),'completed fits.',flush=True)


def admit():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for key in ['runner','model_core','architecture']:assert bind(q[key]['path'])==q[key]
    for ident,item in q['jobs'].items():
        state=ROOT/'jobs'/ident/'state.json';assert not state.exists() or read(state)['status']=='deferred'
        assert bind(item['spec']['path'])==item['spec'] and bind(item['fit_spec']['path'])==item['fit_spec']
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),jobs=q['jobs'],
        rationale='Original1.5GiB reservations exceed fixed-coordinate plus model/metadata allowances. The .5GiB reservation exceeds each audited output envelope and every completed reviewed neural fit. No checkpoints are due before the fixed horizon. Preserve all logical artifacts, numerical specs, IDs, memory/time budgets, global110GiB cap and60GiB free-space floor.',
        effective_at_admission_only_via_qualified_scheduler=True,registered_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]]()
