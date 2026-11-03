"""Report the runtime recovery with the original comparisons and cost rules."""
import argparse

from threadpoolctl import threadpool_limits
from common import H, read, sha
import policy_costs_extended as costs
import report_policy_comparisons as comparisons


def run(kind):
    amendment = read(H / 'scaled-wide-runtime-recovery-intent-v1.json')
    assert amendment['successor_stage'] == 'scaled-wide-evaluation-v2'
    if kind == 'comparisons':
        stage, intent, family, seed = comparisons.CONFIG['scaled_wide']
        assert stage == 'scaled-wide-evaluation-v1' and family == 25
        comparisons.CONFIG['scaled_wide'] = (amendment['successor_stage'], intent, family, seed)
        report = read(H / 'scaled-wide-recovery-report-intent-v1.json')
        assert report['runtime_amendment_sha256'] == sha(H / 'scaled-wide-runtime-recovery-intent-v1.json')
        comparisons.run('scaled_wide', 'scaled-wide-recovery-report-intent-v1.json')
    else:
        assert kind == 'costs'
        costs.STAGES['scaled_wide'] = amendment['successor_stage']
        report = read(H / 'scaled-wide-recovery-cost-intent-v1.json')
        assert report['runtime_amendment_sha256'] == sha(H / 'scaled-wide-runtime-recovery-intent-v1.json')
        costs.run('scaled_wide', 'scaled-wide-recovery-cost-intent-v1.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--kind', choices=['comparisons', 'costs'], required=True)
    with threadpool_limits(limits=2):
        run(parser.parse_args().kind)
