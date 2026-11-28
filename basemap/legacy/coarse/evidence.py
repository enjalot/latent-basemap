"""Scalar-only review packets from completed reports and root audit receipts.

Review packets intentionally omit per-query coordinates, bootstrap samples and
model arrays. Numerical verification stays separate from independent claims
review. Request metadata is selected by field name, never copied wholesale.
"""
from pathlib import Path
from statistics import median
from .io import read, write, bind, now


def serving_scalars(serving):
    modes = {}
    for mode, value in serving['modes'].items():
        cold = value['cold']
        modes[mode] = dict(
            timings=value['timings'],
            max_abs_replay_error=value['max_abs_replay_error'],
            replay_exact=value['replay_exact'],
            cold=dict(
                load_and_first_request_seconds=cold['load_and_first_request_seconds'],
                opened_data_files=cold['opened_data_files'],
                rss_bytes=cold['rss_bytes'],
            ),
            calibration_row_count=len(value['calibration_positions']),
        )
    return dict(
        package=serving['package'], package_bytes=serving['package_bytes'],
        canonical_input_bytes_per_point=serving['canonical_input_bytes_per_point'],
        modes=modes, scope=serving['scope'],
    )


def scalar_packet(root, roster, spec):
    root = Path(root)
    doc = Path(spec['doc'])
    report_path = root / 'reports' / spec['round'] / 'summary.json'
    report = read(report_path)
    result = {key: report[key] for key in [
        'round', 'baseline', 'records', 'contrasts', 'utilities',
        'strict_wins', 'scope',
    ]}
    result['report'] = bind(report_path)
    result['fits'] = {}
    audits = []
    for key, package in report['packages'].items():
        fit = package['fit']
        serving = package['serving']
        graph_ranks=read(fit['pair_graph']['path'])['spec']['positive_ranks'] if fit.get('pair_graph') else None
        positive_columns=fit.get('spec',{}).get('pair_positive_columns')
        if positive_columns is None and graph_ranks is not None:positive_columns=list(range(len(graph_ranks)))
        diagnostics = {}
        for name in ['calibration', 'final_gradient_audit']:
            rows = fit[name]
            diagnostics[name] = dict(
                fixed_A_batch_count=len(rows),
                weighted_gradient_median=median(v['weighted_ratio'] for v in rows) if rows else None,
            )
        result['fits'][key] = dict(
            kind=fit.get('kind','new_fit'),
            dataset=fit['dataset'], arm=fit['arm'], config=fit['config'],
            parameters=fit['parameters'], trainable_parameters=fit['trainable_parameters'],
            updates=fit['updates'], support=fit['coordinate_support_coverage'],
            initialization_source=fit.get('initialization_source'),
            inherited_updates=fit.get('inherited_updates',fit['updates'] if fit.get('kind')=='existing_export_no_fit' else 0),
            inherited_support=fit.get('inherited_support',fit['coordinate_support_coverage'] if fit.get('kind')=='existing_export_no_fit' else 0),
            pair_anchor_count=fit.get('pair_anchor_count'),
            pair_calibration_graph=fit.get('pair_calibration_graph'),
            loss_transform=fit.get('loss_transform'),
            coordinate_anchor=fit.get('coordinate_anchor'),
            fixed_coefficient_reference=fit.get('fixed_coefficient_reference'),
            active_positive_columns=positive_columns,
            active_positive_ranks=[graph_ranks[i] for i in positive_columns] if positive_columns is not None else None,
            loss_frame_policy=fit.get('spec',{}).get('loss_frame_policy'),
            rank_weight_multiplier=fit.get('spec',{}).get('rank_weight_multiplier',1.) if fit['coefficient'] is not None else None,
            optimizer_and_checkpoint_seconds=fit['optimizer_and_checkpoint_seconds'],
            calibration_seconds=fit['calibration_seconds'],
            final_gradient_audit_seconds=fit['final_gradient_audit_seconds'],
            coefficient=fit['coefficient'], clipped_updates=fit['clipped_updates'],
            diagnostics=diagnostics, serving=serving_scalars(serving),
        )
        for mode in serving['modes']:
            base = root / 'verification' / fit['dataset'] / (fit['arm'] + '__' + mode)
            for name in ['measurement-audit.json', 'fit-audit.json']:
                path = base / name
                assert read(path)['status'] == 'pass', path
                audits.append(bind(path))
    write(doc / 'reviews' / (spec['round'] + '-scalar-evidence-v1.json'), result)
    receipts = [read(path) for path in (root / 'receipts').glob('*.json')]
    metadata = dict(
        status='pass', created_utc=now(), audit_count=len(audits), audits=audits,
        failed_numerical_tasks=[r['task'] for r in receipts if r['exit_code'] != 0],
        accounting_snapshot=read(root / 'status.json'),
        report=bind(report_path),
        scope='Root-owned post-run metadata. Independent review covers registrations and scalar claims only; no independent implementation certification or numerical replication.',
    )
    write(doc / 'reviews' / (spec['round'] + '-verification-metadata-v1.json'), metadata)
