"""Original M3 uncertainty with authenticated reuse of completed full-draw components."""
from pathlib import Path
import gc
import sys
import time
import traceback
from .durable_common import bind, checked, read, write
from .owner_m3_final_projection_v1 import completed
from .owner_m3_profiles_v1 import serial


def quantiles(values, np):
    from .m3_uncertainty_v1 import QUANTILES
    result = np.sort(values, axis=0)[np.maximum(0, np.ceil(len(values)*QUANTILES).astype(np.int64)-1)].T
    result[np.isnan(values).any(axis=0)] = np.nan
    return result


def intervals(points, samples, np):
    if samples.shape[0] != 65536 or samples.shape[1:] != points.shape:
        raise ValueError('Original full65536 samples and aligned points required')
    flat = samples.reshape(65536,-1)
    result = []
    for j, point in enumerate(points.ravel()):
        values = flat[:,j]
        undefined = int(np.isnan(values).sum())
        invalid = undefined > 0 or np.isnan(point)
        bounds = None if invalid else [serial(v) for v in np.sort(values)[[1638,63897]]]
        result.append(dict(point=serial(point), interval95=bounds,
            status='unresolved_undefined_arithmetic' if invalid else 'defined',
            attempted_replicates=65536, undefined_replicates=undefined,
            positive_infinity_replicates=int(np.isposinf(values).sum()),
            negative_infinity_replicates=int(np.isneginf(values).sum())))
    return dict(shape=list(points.shape), row_major=result)


def run(spec, out, np):
    from .m3_uncertainty_v1 import resample
    from .owner_r4_profiles_v1 import unbundle
    from .owner_r4_truth_v1 import bundle
    from experiments.benchmark_20261019.truth import array_sha256
    science=read(checked(spec['scientific']))
    profiles, profile_binding=completed(**spec['profiles'])
    if profiles['dataset']!=spec['dataset'] or profiles['scientific']!=spec['scientific']:
        raise ValueError('Original scientific profile producer differs')
    if np.__version__!='2.4.4':
        raise ValueError('Registered NumPy2.4.4 PCG64 required')
    vectors,definitions={},{}
    ids=families=names=None
    for arm in ('O6','A2','M256','F0'):
        key=spec['dataset']+'-'+arm+'-screen-primary'
        record=profiles['records'][key]
        qi=np.load(checked(record['query_ids']),allow_pickle=False)
        qf=np.load(checked(record['query_families']),allow_pickle=False)
        values=np.load(checked(record['values']),allow_pickle=False)
        if values.shape!=(4096,45) or len(np.unique(qf))!=4096:
            raise ValueError('Original4096 distinct dev families and45columns required')
        if ids is None:
            ids,families,names=qi,qf,record['columns']
        elif not np.array_equal(qi,ids) or not np.array_equal(qf,families) or names!=record['columns']:
            raise ValueError('Paired profile order/families/metrics differ')
        vectors[arm]=values
        definitions[arm]=dict(profile_id=key,values=record['values'],estimand='Per-query outcome distribution')
    with np.errstate(invalid='ignore'):
        for control in ('M256','A2'):
            key='O6-minus-'+control
            vectors[key]=vectors['O6']-vectors[control]
            definitions[key]=dict(left='O6',right=control,
                estimand='Mean paired per-query difference; distribution of paired differences additionally labeled. Marginal-quantile differences are separately retained using the same family draws.')
    seed=science['uncertainty']['seeds'][spec['dataset']]
    records={};shared_digest=None;shared_initial=None;shared_final=None
    reuse = spec.get('reuse_completed', {})
    if reuse:
        predecessor = read(checked(spec['reuse_predecessor_receipt']))
        predecessor_spec = read(checked(predecessor['spec']))
        if (predecessor['status'] not in ('failed', 'complete')
                or predecessor_spec['scientific'] != spec['scientific']
                or predecessor_spec['profiles'] != spec['profiles']
                or predecessor_spec['dataset'] != spec['dataset']):
            raise ValueError('Reuse requires a terminal original task with identical source/profile/science')
        if not set(reuse).issubset(vectors):
            raise ValueError('Unexpected completed component')
    for name,values in vectors.items():
        if name in reuse:
            old = reuse[name]
            saved = read(checked(old['samples']))
            summary = read(checked(old['summary']))
            meta = saved['metadata']
            expected_shapes = {'bootstrap_mean':[65536,45], 'bootstrap_quantiles':[65536,45,9],
                'point_mean':[45], 'point_quantiles':[45,9]}
            if name.startswith('O6-minus-'):
                expected_shapes.update(bootstrap_marginal_quantile_difference=[65536,45,9],
                    point_marginal_quantile_difference=[45,9])
            if (not meta.get('full_original_stream') or meta['replicates'] != 65536 or meta['seed'] != seed
                    or summary['definition'] != definitions[name] or summary['columns'] != names
                    or any(saved['arrays'][k]['shape'] != shape for k,shape in expected_shapes.items())
                    or summary['means']['shape'] != [45] or summary['quantiles']['shape'] != [45,9]):
                raise ValueError('Completed original component identity/shape differs: '+name)
            # Authenticate bytes now. Array arithmetic is reused, not rerun; later
            # contrast construction uses the unchanged checked unbundle reader.
            checked(saved['array_archive'])
            for label,key in [('digest','draw_int64_le_sha256'),('initial','initial_rng_state'),('final','final_rng_state')]:
                previous={'digest':shared_digest,'initial':shared_initial,'final':shared_final}[label]
                if previous is not None and previous != meta[key]:
                    raise AssertionError('Reused models/contrasts did not share exact family stream')
            shared_digest=meta['draw_int64_le_sha256']
            shared_initial=meta['initial_rng_state'];shared_final=meta['final_rng_state']
            records[name]=dict(samples=old['samples'],summary=old['summary'],definition=definitions[name],
                elapsed_seconds=0.,draw_int64_le_sha256=shared_digest,
                reused_completed_component_from=spec['reuse_predecessor_receipt'],
                inherited_execution_cost='Original failed/completed receipt remains charged separately; zero here means no new resampling, not free inherited work.')
            write(out/'component_progress.json',dict(completed=list(records),records=records))
            continue

        folder=out/'retained'/name
        folder.mkdir()
        t=time.monotonic()
        samples=resample(values,seed,replicates=65536,batch=128,
            progress=lambda n:write(out/'progress.json',dict(current=name,replicates=n,
                required_replicates=65536,completed=list(records))))
        for label,key in [('digest','draw_int64_le_sha256'),('initial','initial_rng_state'),('final','final_rng_state')]:
            previous={'digest':shared_digest,'initial':shared_initial,'final':shared_final}[label]
            if previous is not None and previous!=samples[key]:
                raise AssertionError('Models/contrasts did not share the exact family stream')
        shared_digest=samples['draw_int64_le_sha256']
        shared_initial=samples['initial_rng_state'];shared_final=samples['final_rng_state']
        samples['point_quantiles']=quantiles(values,np)
        summary=dict(definition=definitions[name],columns=names,
            means=intervals(samples['point_mean'],samples['bootstrap_mean'],np),
            quantiles=intervals(samples['point_quantiles'],samples['bootstrap_quantiles'],np))
        if name.startswith('O6-minus-'):
            control=name.removeprefix('O6-minus-')
            left=unbundle(records['O6']['samples'])
            right=unbundle(records[control]['samples'])
            with np.errstate(invalid='ignore'):
                samples['bootstrap_marginal_quantile_difference']=left['bootstrap_quantiles']-right['bootstrap_quantiles']
                samples['point_marginal_quantile_difference']=left['point_quantiles']-right['point_quantiles']
            summary['marginal_quantile_difference']=intervals(samples['point_marginal_quantile_difference'],
                samples['bootstrap_marginal_quantile_difference'],np)
            del left,right
        write(folder/'samples.json',bundle(folder/'samples.npz',samples))
        write(folder/'summary.json',summary)
        records[name]=dict(samples=bind(folder/'samples.json'),summary=bind(folder/'summary.json'),
            definition=definitions[name],elapsed_seconds=time.monotonic()-t,
            draw_int64_le_sha256=shared_digest)
        del samples,summary
        gc.collect()
        write(out/'progress.json',dict(completed=list(records),records=records))
        write(out/'component_progress.json',dict(completed=list(records),records=records))
    gates={}
    for control in ('M256','A2'):
        summary=read(checked(records['O6-minus-'+control]['summary']))
        means={name:summary['means']['row_major'][i] for i,name in enumerate(names)}
        def lower(name,threshold,point=None):
            value=means[name]
            if value['status']!='defined':return None
            return bool(value['interval95'][0]>threshold and (point is None or value['point']>=point))
        zero=means['zero_recall:0']
        checks={'B15_point_gain_at_least_0_005_and_lower_above0':lower('recall:0',0.,.005),
            'B250_lower_above_minus0_01':lower('recall:1',-.01),
            'B2000_lower_above_minus0_01':lower('recall:2',-.01),
            'zero_B15_difference_upper_below0_01':None if zero['status']!='defined' else zero['interval95'][1]<.01}
        gates[control]=dict(checks=checks,passed=all(v is True for v in checks.values()),
            unresolved=any(v is None for v in checks.values()),
            endpoints={k:means[k] for k in ('recall:0','recall:1','recall:2','zero_recall:0')})
    return dict(dataset=spec['dataset'],scientific=spec['scientific'],profiles=profile_binding,
        records=records,columns=names,seed=seed,replicates=65536,
        reused_completed_components=list(reuse),
        reused_predecessor_receipt=spec.get('reuse_predecessor_receipt'),
        query_ids_sha256=array_sha256(ids),query_families_sha256=array_sha256(families),
        shared_draw_int64_le_sha256=shared_digest,initial_rng_state=shared_initial,final_rng_state=shared_final,
        original_gates=gates,both_controls_trigger=all(v['passed'] for v in gates.values()),
        interval='Original pointwise95 percentile empirical inverse CDF, indices1638/63897 of all65536 attempts. No multiple-testing or simultaneous95 claim.',
        scope='Original four primary maps and two paired controls for one source. All45means and nine quantiles, with infinities/undefined attempts retained. Contrast quantiles of paired differences and differences of marginal quantiles are separately labeled. No cohort intervals, seed/support inference, cross-source pooling or promotion claim.')


def main(path):
    spec=read(path);out=Path(spec['output']);(out/'retained').mkdir(parents=True,exist_ok=True);(out/'scratch').mkdir(exist_ok=True);start=time.monotonic()
    try:
        from .owner_p4_worker_v1 import environment
        np,torch,guard=environment(spec)
        result=run(spec,out,np)
        write(out/'result.json',dict(status='complete',result=result,elapsed_seconds=time.monotonic()-start))
    except BaseException as exc:
        write(out/'result.json',dict(status='failed',error=str(exc),traceback=traceback.format_exc(),scientific_rejection=False,elapsed_seconds=time.monotonic()-start));raise


if __name__=='__main__':main(sys.argv[1])
