"""Guarded companion comparison against the retained OpenAlex engines."""
from pathlib import Path
import numpy as np
from common import H, read, write, sha, now
from fresh_validation_math import Workflow, REGISTRY_SHA

REQUIRED = ['fresh_incumbent_math.py', 'fresh_incumbent_native.py', 'fresh_incumbent_source.py',
            'fresh_incumbent_placement.py', 'fresh_incumbent_evaluation.py', 'fresh_incumbent_report.py']

def validate_opening(w, contract):
    block = contract['incumbent_comparison']
    assert block['reference_rows'] == 217782
    assert block['source_search_policy'] == 'qualified_rebuilt_ANN;placement_replay_uses_recorded_old_neighbors'
    assert block['contrasts'] and block['cost_basis']['artifacts'] and block['inference']['draws'] == 20000
    assert block['inference']['unit'] == 'unique query family'
    cat = block['catalog']; w.bind(cat['path'], cat['sha256'])
    assert read(cat['path'])['reserved_registry_sha256'] == REGISTRY_SHA
    root = Path(block['canary']['path'])
    w.bind(root/'summary.json', block['canary']['summary_sha256'])
    terminal = read(root/'terminal.json')
    assert terminal['status'] == 'complete' and terminal['summary_sha256'] == block['canary']['summary_sha256']
    summary = read(root/'summary.json'); assert summary['mode'] == 'development_canary'
    p = root/'canary-qualification.json'; w.bind(p, summary['canary_qualification_sha256'])
    q = read(p)
    assert q['status'] == 'passed' and q['queries'] >= 16 and not q['fresh_queries_opened']
    assert q['catalog_sha256'] == cat['sha256'] and q['source_rebuild_qualified']
    assert all(q[k] for k in ['native_bitexact', 'conditional_bitexact', 'local_mix_bitexact', 'retained_scores_bitexact'])
    qualified_code = {Path(p).name: digest for p, digest in q['implementation_bindings'].items()}
    for f in REQUIRED:
        path = str(Path(__file__).parent/f)
        assert path in contract['implementation_bindings']
        w.bind(path, contract['implementation_bindings'][path])
        assert qualified_code[f] == contract['implementation_bindings'][path]
    for case, columns in block['contrasts'].items():
        assert case in ['openalex-2d', 'openalex-3d'] and columns
        labels = {r['label'] for r in w.recipes if f"{r['name']}-{r['dimension']}d" == case}
        for c in columns:
            assert c['candidate'] in labels and c['control'] == 'retained_incumbent'
            assert c['budget'] in [15, 250, 2000, 16000] and np.isfinite(c['minimum_delta'])
    return block

class Strong:
    def __init__(self, intent_name):
        self.intent_path = H/intent_name; self.intent = read(self.intent_path)
        self.w = Workflow(self.intent['base_intent_name'])
        self.w.bind(self.intent_path); self.intent_sha = sha(self.intent_path)
        assert self.intent['mode'] == self.w.mode
        cat = self.intent['catalog']; self.w.bind(cat['path'], cat['sha256'])
        self.catalog = read(cat['path'])
        assert self.catalog['status'] == 'prepared_retained_comparison_not_opening_contract'
        terminal = read(Path(cat['path']).parent/'terminal.json')
        assert terminal['status'] == 'complete'
        self.w.bind(Path(cat['path']).parent/'summary.json', terminal['summary_sha256'])
        for p, digest in self.catalog['bindings'].items(): self.w.bind(p, digest)
        if self.w.mode == 'fresh':
            self.block = validate_opening(self.w, self.w.contract)
            assert self.block['catalog'] == cat
            assert self.block['companion_intent_sha256'] == self.intent_sha
        else: self.block = None
        self.role, self.positions, self.families = self.w.query_role('openalex')
        self.nref = self.catalog['reference_rows']; assert self.nref == 217782

    @property
    def mode(self): return self.w.mode

    def old_array(self, root, filename, summary=False):
        root = Path(root); rp = root/('summary.json' if summary else 'complete.json')
        self.w.bind(rp); r = read(rp)
        return self.w.array({'path': str(root/filename), 'sha256': r['files'][filename]})

    def upstream(self, label):
        root = H/self.intent[label+'_stage']; terminal = read(root/'terminal.json')
        assert terminal['status'] == 'complete'
        self.w.bind(root/'summary.json', terminal['summary_sha256'])
        summary = read(root/'summary.json')
        assert summary['intent_sha256'] == self.intent_sha and summary['mode'] == self.mode
        self.w.bind(root/'bindings.json', summary['bindings_sha256'])
        for p, digest in read(root/'bindings.json').items(): self.w.bind(p, digest)
        for f, digest in summary.get('files', {}).items(): self.w.bind(root/f, digest)
        return root, summary

    def queries(self, out):
        write(out/'opening-gate.json', {'status': 'passed', 'utc': now(), 'mode': self.mode,
            'intent_sha256': self.intent_sha, 'opening_contract': self.w.intent.get('opening_contract'),
            'fresh_vectors_read_before_gate': False})
        x = np.array(self.w.local_array(self.role, 'query-vectors.f32.npy')[self.positions])
        rows = self.w.local_array(self.role, 'query-rows.u32.npy')[self.positions]
        return x, rows

    def finish(self, out, **record):
        write(out/'intent.json', self.intent); write(out/'bindings.json', self.w.bindings)
        write(out/'summary.json', {'status': 'complete', 'utc': now(), 'mode': self.mode,
            'intent_sha256': self.intent_sha, 'catalog_sha256': self.intent['catalog']['sha256'],
            'bindings_sha256': sha(out/'bindings.json'),
            'files': {p.name: sha(p) for p in out.glob('*.npy')}, **record})
