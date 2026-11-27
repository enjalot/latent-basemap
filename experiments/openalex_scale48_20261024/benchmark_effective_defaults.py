"""Expose scale-dependent consequences of the pinned UMAP constructor defaults."""
from .common import *
import ast
import csv
import io


FIELDS=['optimizer','compatibility_layout','negative_selection_range','negative_sample_scale',
        'negative_sample_scale_adaptation_samples','exclude_graph_neighbors','densmap',
        'repulsion_strength','learning_rate']


def run():
    from experiments.benchmark_20261019.methods import umap_source_identity
    from umap import UMAP
    import umap.umap_ as implementation
    import umap.layouts as layouts
    identity=umap_source_identity();assert identity['version']=='0.6.0'
    entry=REPO/'experiments/benchmark_20261019/run.py'
    tree=ast.parse(entry.read_text())
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='UMAP']
    assert len(calls)==1
    explicit={k.arg for k in calls[0].keywords};assert not explicit.intersection(FIELDS)
    assert explicit=={'n_components','n_neighbors','metric','min_dist','spread','negative_sample_rate',
                     'random_state','transform_seed','n_epochs','init','n_jobs','low_memory','precomputed_knn','verbose'}
    params=UMAP().get_params(deep=False);defaults={key:params[key] for key in FIELDS}
    assert defaults==dict(optimizer='adam',compatibility_layout=False,negative_selection_range=200000,
        negative_sample_scale=None,negative_sample_scale_adaptation_samples=128,
        exclude_graph_neighbors=False,densmap=False,repulsion_strength=1.0,learning_rate=1.0)
    # Reconcile the executable defaults with the constructor source, avoiding
    # a description based only on a version string or external documentation.
    cls=next(n for n in ast.parse(Path(implementation.__file__).read_text()).body if isinstance(n,ast.ClassDef) and n.name=='UMAP')
    constructor=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    formal={a.arg:v for a,v in zip(constructor.args.args[-len(constructor.args.defaults):],constructor.args.defaults)}
    assert {key:ast.literal_eval(formal[key]) for key in FIELDS}==defaults
    forecast=ROOT/'registrations/benchmark-fit-cost-forecast-v1.json';records=[];pending=[]
    for condition in read(forecast)['records']:
        if not condition['method'].startswith('U'):continue
        pairs=[(Path(x['fit']['path']),Path(x['review']['path'])) for x in condition['historical']]
        pairs.append((Path(condition['target_fit']),Path(condition['target_review'])))
        for fp,rp in pairs:
            if not fp.exists() or not rp.exists():pending.append(dict(dataset=condition['dataset'],method=condition['method'],fit=str(fp)));continue
            fit=read(fp);review=read(rp)
            if fit['status']!='complete' or review['status']!='passed':continue
            assert review['fit_receipt']==bind(fp) and not review['failures']
            assert fit['umap_source_identity']==identity
            n=fit['training_size'];assert n in [524288,2000000,4000000]
            assert fit['parameters']['init']=='spectral' and review['effective_epochs']==200
            fraction=min(defaults['negative_selection_range'],n)/n
            records.append(dict(dataset=condition['dataset'],method=condition['method'],training_rows=n,
                fit=bind(fp),review=bind(rp),source_identity_exact=True,explicit_recipe=fit['parameters'],
                effective_unlisted_defaults=defaults,negative_window_fraction=fraction,
                initial_negative_force_scale_prior=fraction**.75,
                initial_axis_spread_target=3*__import__('math').log10(n),effective_epochs=200))
    assert len({r['fit']['path'] for r in records})==len(records)
    rows=[dict(training_rows=n,negative_window=200000,negative_window_fraction=200000/n,
               initial_negative_scale_prior=(200000/n)**.75,initial_axis_spread_target=3*__import__('math').log10(n))
          for n in [524288,2000000,4000000]]
    text=['# Pinned UMAP defaults and scaling','',
        f'{len(records)} accepted fits match every Python-source hash in the pinned UMAP package. {len(pending)} targets await fit/review. This audit reads no retrieval or protected outcome.',
        '',
        'The common recipe explicitly supplies spectral initialization, source-neighbor count, negative-sample rate and other published settings. The same entrypoint leaves the following constructor defaults implicit: Adam optimization, a 200,000-position negative-selection window, automatic negative-scale adaptation with 128 sampled anchors, no graph-neighbor exclusion, and no densMAP term. These defaults are verified from the actual constructor and source, not inferred from the package version.',
        '',
        '| Support rows | Negative window | Fraction of population | Initial negative-force scale prior | Initial axis spread target |',
        '| ---: | ---: | ---: | ---: | ---: |']
    for r in rows:text.append(f"| {r['training_rows']:,} | 200,000 | {r['negative_window_fraction']:.4%} | {r['initial_negative_scale_prior']:.6f} | {r['initial_axis_spread_target']:.4f} |")
    text += ['',
        'For the Euclidean Adam path, the negative window is contiguous in a projection ordering of the current map, refreshed during optimization. It is not a source-space k-nearest-neighbor set or a guaranteed Euclidean ball. The range schedule is constant within a run. The automatic force-scale prior is (min(window,N)/N)^0.75; sampled force-ratio adaptation subsequently changes it. The table reports its initial value, not the realized final force scale.',
        '',
        'The initial coordinate spread is also normalized using 3×log10(N) when repulsion strength is one. The modern optimizer multiplies its negative-sample interval by1.5; the configured rates5/60 remain recipe labels, not literal executed negative counts. Positive-edge schedules, negative candidates and rejected/self draws require their own accounting.',
        '',
        'Consequently, the fixed recipe has scale-dependent relative locality and force scaling. This is consistent code across scales, not a discovered recipe mismatch. It does not establish the cause of Fineweb’s reversal. An informative follow-up would compare the fixed absolute window with a fixed population fraction using the same saved graph, starting coordinates and optimizer exposure. Spectral initialization and additional optimization must have matched controls.',
        '',
        'The connection to [Damrich and Hamprecht (2021)](https://papers.nips.cc/paper/2021/hash/2de5d16682c3c35007e4e92982f1a2ba-Abstract.html) is the distinction between a stated objective and its sampling-dependent effective forces. Their analysis concerns a different UMAP optimization implementation; its equations are not asserted to describe this pinned Adam/window/adaptation path.',
        '']
    directory=ROOT/'delivery';document=directory/'benchmark-effective-defaults.md';document.write_text('\n'.join(text))
    stream=io.StringIO();writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    cp=directory/'benchmark-effective-defaults.csv';cp.write_text(stream.getvalue())
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ');report=ROOT/'reports/benchmark-effective-defaults'/(stamp+'.json')
    immutable(report,dict(status='passed',observed_utc=now(),fit_forecast_roster=bind(forecast),records=records,pending=pending,
        runtime_identity=identity,entrypoint=bind(entry),explicit_constructor_fields=sorted(explicit),
        implicit_defaults=defaults,constructor_source_replayed=True,derived_scale_table=rows,
        implementation=bind(implementation.__file__),layout_source=bind(layouts.__file__),
        interpretation='Metadata and code audit,not a causal finding or a new benchmark condition. Initial scale priors are distinct from realized adaptation.',
        document=bind(document),csv=bind(cp),source=bind(Path(__file__)),protected_roles_opened=False))
    write(ROOT/'reports/benchmark-effective-defaults-latest.json',dict(report=bind(report),document=bind(document),csv=bind(cp)))
    print(json.dumps(dict(accepted_fits=len(records),pending=len(pending),defaults=defaults,report=str(report))))


if __name__=='__main__':run()
