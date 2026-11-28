"""Register one bounded normalization transfer study without changing primary runs."""
from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
from common import ROOT, sha256, write_json, disk_guard
import native
import normalization_objective as objective

CAMPAIGN = ROOT / 'research/fidelity-20261017'
STUDY = CAMPAIGN / 'normalization-v1'


def run():
    if (STUDY / 'contract.json').exists():
        raise ValueError('Study already registered')
    cpu = json.loads((STUDY / 'cpu-qualification.json').read_text())
    if cpu['status'] != 'passed':
        raise ValueError('CPU qualification required')
    for name, digest in cpu['files_sha256'].items():
        if sha256(Path(__file__).with_name(name)) != digest:
            raise ValueError('Changed CPU-qualified implementation')
    parents = {}
    for dimension in [2, 3]:
        folder = CAMPAIGN / f'dose/constant-{dimension}d/u0200000'
        receipt = json.loads((folder / 'complete.json').read_text())
        if receipt['status'] != 'complete' or receipt['completed_total'] != 200000:
            raise ValueError('Qualified200K parent required')
        for name, digest in receipt['files'].items():
            if sha256(folder / name) != digest:
                raise ValueError('Changed parent artifact')
        parents[str(dimension)] = {'directory': str(folder), 'receipt_sha256': sha256(folder / 'complete.json'),
            'checkpoint_sha256': receipt['files']['checkpoint.pt']}
    graph = ROOT / 'training/uniform-2000000/graph'
    gr = json.loads((graph / 'complete.json').read_text())
    if gr['status'] != 'passed':
        raise ValueError('Qualified graph required')
    np.testing.assert_array_equal(np.load(graph / 'store_rows.u32.npy'),
        np.load(ROOT / 'qualified-selection/pool_store_rows.u32.npy', mmap_mode='r')[:2000000])
    prior = Path('/home/enjalot/code/latent-labs/logs/process/2026-09-12_card024-result.md')
    resource = disk_guard(ROOT, 8 * 2**30)
    plan = {'status': 'registered', 'created_utc': datetime.now(timezone.utc).isoformat(),
        'deadline_utc': '2026-10-18T00:25:27Z', 'dimensions': [2, 3], 'arms': objective.ARMS,
        'candidate': 'learned_logit', 'training_rows': 2000000,
        'parent_total_updates': 200000, 'target_total_updates': 300000,
        'milestones_total_updates': [250000, 300000], 'additional_updates_per_arm': 100000,
        'new_fits': 6, 'total_additional_updates': 600000,
        'parents': parents, 'graph_receipt_sha256': sha256(graph / 'complete.json'),
        'rationale': 'Test learned global contrastive normalization as an objective intervention after fixed-anchor refinement lowered tight recall',
        'prior_evidence': {'path': str(prior), 'sha256': sha256(prior),
            'finding': 'Card024 learned normalization improved recall on300K DINO2D but failed continuity; grouped InfoNCE later lost recall; neither was promoted'},
        'primary_source': 'https://arxiv.org/html/2206.01816v2',
        'transfer_scope': 'New DenseOn2M continuation in2D/3D; not a reproduction of NCVis or vanilla t-SNE',
        'held_constant': 'All new arms share parent model/moments/scaler/RNG, graph, full-size replacement sampling, batch, successful-update dose, native architecture and model optimizer',
        'noise': 'Uniform ordered nonself pairs via a bijection from N-1 tails; graph-neighbor noise is allowed',
        'noise_probability': 1 / (2000000 * 1999999),
        'actual_noise_positive_ratio': (native.BATCH - native.POSITIVES) / native.POSITIVES,
        'losses': {'plain_bce': 'Mean BCE(qhat,labels) with original probability clamp',
            'fixed_logit': 'Mean BCEWithLogits(log(qhat)-beta,labels), beta fixed0',
            'learned_logit': 'Same as fixed_logit, beta initialized0 and learned'},
        'qhat': '1/(1+1.9328*(squared_distance**0.7905)); finite zero-gradient guard',
        'beta_relation': 'beta=logZ+log(actual_noise_positive_ratio)-log(N*(N-1))',
        'beta_optimizer': {'algorithm': 'AdamW', 'learning_rate': objective.BETA_LR, 'weight_decay': 0, 'clip': None},
        'model_optimizer': {'learning_rate': native.CONFIG['learning_rate'], 'weight_decay': native.CONFIG['weight_decay'],
            'gradient_norm_clip': 1, 'state': 'Continue parent moments; no reset'},
        'changed_in_all_new_arms': 'No fog weight or tanh loss cap; nonself noise replaces the practical baseline self-allowed noise',
        'attribution': 'Learned versus fixed isolates scalar learning. Comparisons with plain BCE or original continuation change the classifier or the combined objective/noise policy.',
        'evaluation': {'queries': 5000, 'references': 250000, 'source_k': 15,
            'recall_budgets': [15, 30, 50, 100, 250, 500, 1000, 2000],
            'continuity': 'Complete source-k rank penalty on the same disjoint reference panel; expected integer-rank penalty across map ties; denominator k*(2*N-3*k+1)/2',
            'continuity_note': 'This normalizer uses N reference candidates, with no query-self row. It is not copied from a transductive N-includes-self formula.'},
        'selection': {'checkpoint': 300000, 'candidate': 'learned_logit',
            'controls': ['plain_bce', 'fixed_logit', 'original_constant_300k'],
            'B15_gain_min': .01, 'B15_family95_lower_min': 0,
            'B250_B2000_loss_max': .005, 'cohort_macro_loss_max_all8budgets': .01,
            'continuity_loss_max': .005, 'comparisons': 'All three controls, both dimensions assessed separately',
            'bootstrap': '10000 paired query draws, family24 over2dimensions*3controls*(B15,B250,B2000,continuity)',
            'bootstrap_seed': 2026101715, 'no_new_final_test_or_default_selection': True},
        'gpu_admission': 'After primary1M, annealing, density and large-anchor preparation GPU processes exit; independent CPU fitting/scoring may overlap',
        'gpu_program_cap_seconds': 14400, 'cap_policy': 'One shared elapsed4h window including setup, canaries, failed attempts and fits; never reset',
        'device_gates': 'Fresh-process64+64 versus128 full-state restart for each of6 arms; scalar activity and fixed-scalar checks; measured full-dose runtime forecast before production',
        'additional_storage_plan_gib': 8, 'campaign_storage_plan_gib': 116,
        'free_disk_floor_gib': 150, 'host_available_floor_gib': 16, 'whole_device_cap_bytes': 30000000000,
        'free_gib_at_registration': resource / 2**30,
        'cpu_qualification_sha256': sha256(STUDY / 'cpu-qualification.json'),
        'final_test_queries_used': False, 'full125m_projection_complete': False}
    write_json(STUDY / 'contract.json', plan)
    print({'status': 'registered', 'new_fits': 6, 'total_additional_updates': 600000,
        'gpu_gates_pending': True, 'free_gib': resource / 2**30})


if __name__ == '__main__':
    run()
