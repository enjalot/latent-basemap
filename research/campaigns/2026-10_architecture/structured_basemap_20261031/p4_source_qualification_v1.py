"""UNEXECUTED P4 graph-law fixtures; supervised numerical use only."""
import numpy as np
import torch
from .p4_source_assets_v1 import canonical_graph,POLICY
from .p4_events_v1 import Events


def fixture():
    return (np.array([3,0,1,2,4,5,2,0],np.int32),
        np.array([2,1,0,2,4,0,3,4],np.int32),
        np.array([.5,.25,.125,.0625,.03125,.015625,.0078125,.00390625],np.float32),
        np.array([10,14,22,31,41,55],np.int64),np.array([1,1,2,2,3,3],np.uint32))


def require(value,message):
    if not value:raise AssertionError(message)


def rejected(values):
    try:canonical_graph(*values)
    except ValueError:return
    raise AssertionError('Malformed original graph accepted')


def run_fixture_suite(device='cpu'):
    data=fixture();arrays,report=canonical_graph(*data)
    # Explicit scalar reconstruction from the original tuples, no CSR helper.
    original=list(zip(data[0].tolist(),data[1].tolist(),data[2].tolist()))
    retained=sorted((a,b,w) for a,b,w in original if a!=b)
    expected_targets=[b for a,b,w in retained];expected_offsets=[0]
    for row in range(6):expected_offsets.append(expected_offsets[-1]+sum(a==row for a,b,w in retained))
    require(arrays['offsets'].tolist()==expected_offsets==[0,2,3,4,5,5,6],'Exact directed CSR offsets')
    require(arrays['targets'].tolist()==expected_targets==[1,4,0,3,2,0],'All nonself neighbors retained')
    require(arrays['original_weights'].tobytes()==np.array([w for a,b,w in retained],np.float32).tobytes(),'Exact original aligned FP32 weights')
    require(report['removed_self_edges']==2 and report['retained_nonself_same_family_edges']==4,'Self versus same-family policies differ')
    require(report['positive_degree_anchors']==5 and report['zero_degree_anchors']==1 and arrays['zero_degree_ids'].tolist()==[41],'Original zero-degree exceptions')
    require(report['retained_mass']==sum(w for a,b,w in retained),'Exact dyadic original mass diagnostic')
    require(report['positive_degree_families']==3,'Family exposure population')

    # Event weights must not affect binary uniform-neighbor sampling.
    changed=list(fixture());changed[2]=changed[2]*np.float32(4)
    other,_=canonical_graph(*changed)
    streams=[]
    for values in (arrays,other):
        streams.append(Events(torch.from_numpy(values['offsets']).to(device),torch.from_numpy(values['targets']).to(device),
            torch.from_numpy(values['ordered_ids']).to(device),stage='warm',identity={'synthetic':True,'policy':POLICY}))
    packs=[s.next() for s in streams]
    require(packs[0].digest(streams[0].ids)==packs[1].digest(streams[1].ids),'Original fuzzy weights incorrectly changed binary event law')
    for stream,pack in zip(streams,packs):
        require(set(pack.left[:1638].cpu().tolist())=={0,1,2,3,5},'Positive anchors include wrong zero-degree row')
        original_pairs={(a,b) for a,b,w in retained}
        require(all(pair in original_pairs for pair in zip(pack.left[:1638].cpu().tolist(),pack.right[:1638].cpu().tolist())),'Event producer invented/dropped graph policy')
        stream.commit()
        require(int(stream.anchor_counts[4])==0 and int(stream.anchor_counts.sum())==1638,'Exact positive-anchor exposure')

    bad=list(fixture());bad[0]=np.append(bad[0],bad[0][0]);bad[1]=np.append(bad[1],bad[1][0]);bad[2]=np.append(bad[2],bad[2][0]);rejected(bad)
    for weight in (0.,-1.,float('inf'),float('nan')):
        bad=list(fixture());bad[2][0]=weight;rejected(bad)
    for column,value in ((0,-1),(1,6)):
        bad=list(fixture());bad[column][0]=value;rejected(bad)
    for column in (0,1,2,3,4):
        bad=list(fixture());bad[column]=bad[column].astype(np.float64);rejected(bad)
    bad=list(fixture());bad[3][0]=bad[3][1];rejected(bad)
    bad=list(fixture());bad[3][0]=-1;rejected(bad)
    bad=list(fixture());bad[4]=bad[4][:-1];rejected(bad)
    bad=list(fixture());bad[0]=bad[0][:0];bad[1]=bad[1][:0];bad[2]=bad[2][:0];rejected(bad)
    bad=list(fixture());bad[0]=np.arange(6,dtype=np.int32);bad[1]=bad[0].copy();bad[2]=np.ones(6,np.float32);rejected(bad)
    bad=list(fixture());bad[0]=np.array([2,2],np.int32);bad[1]=bad[0].copy();bad[2]=np.ones(2,np.float32);rejected(bad)

    # Outputs own their bytes; caller edits cannot rewrite authenticated assets.
    data=list(fixture());owned,_=canonical_graph(*data)
    snapshots={name:value.tobytes() for name,value in owned.items()}
    for value in data:value.fill(0)
    require(all(value.tobytes()==snapshots[name] for name,value in owned.items()),'External source alias mutated canonical graph')
    return dict(status='passed',backend=str(device),policy=POLICY,
        checks=['independent_exact_directed_CSR_and_FP32_weight_oracle','self_removed_same_family_retained',
            'zero_degree_ID_and_family_population','weights_do_not_change_actual_binary_events',
            'malformed_duplicate_nonpositive_population_rejection','external_alias_independence'],
        scope='Synthetic graph/event law only; real MONET1M lineage,999000-anchor gate, native serving, actual memory/cost and complete model/optimizer resume remain unqualified.')
