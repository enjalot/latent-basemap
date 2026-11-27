"""Execute frozen matched arms after corrected baseline admission."""
from __future__ import annotations
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import time
import numpy as np
from .bootstrap import ROOT, REPO, sha, write
from .correction_scores import run_job


def await_pass(path):
    deadline = datetime.fromisoformat(json.loads((ROOT/'campaign.json').read_text())['new_fit_cutoff_utc'])
    while not path.exists():
        assert datetime.now(timezone.utc) < deadline, f'waiting past fit cutoff: {path}'
        time.sleep(20)
    value = json.loads(path.read_text())
    assert value['status'] == 'passed', str(path)


def stage_miner(entry, registration):
    output = ROOT / 'triplets' / entry['key']
    if (output/'receipt.json').exists():
        assert json.loads((output/'receipt.json').read_text())['status'] == 'complete'
        return output/'receipt.json'
    base = json.loads(Path(entry['parent_spec']).read_text())
    n = entry['training_rows']
    graph_root = Path(base['edges_path']).parent.parent
    gp = graph_root/'materialized/gather_receipt.json'
    g = json.loads(gp.read_text())
    if not Path(g['output']['path']).exists():
        assert n == 524288
        large_gp = graph_root.parent/'2m/materialized/gather_receipt.json'
        large = json.loads(large_gp.read_text())
        assert sha(large['output']['path']) == large['output']['sha256']
        for name in ('ordered_ids_path','store_rows_path'):
            np.testing.assert_array_equal(np.load(g['role_identity'][name]),
                                          np.load(large['role_identity'][name],mmap_mode='r')[:n])
        cache = ROOT/'training-cache'/entry['key']
        cache.mkdir(parents=True,exist_ok=True)
        matrix = cache/'train_vectors.npy'
        assert not matrix.exists()
        np.save(matrix,np.load(large['output']['path'],mmap_mode='r')[:n])
        assert sha(matrix) == g['output']['sha256']
        g['output']['path'] = str(matrix)
        g['reconstruction'] = dict(original_receipt=str(gp),original_receipt_sha256=sha(gp),
                                   parent_receipt=str(large_gp),parent_receipt_sha256=sha(large_gp),
                                   method='verified nested-prefix copy',matches_original_file_sha256=True)
        gp = cache/'gather_receipt.json'
        write(gp,g)
    mining = registration['mining']
    spec = {**entry, **{k:mining[k] for k in ('map_candidates','source_radius_multiplier','source_absolute_margin','seed')},
            'parent_fit_sha256':sha(entry['parent_fit']),'parent_review_sha256':sha(entry['parent_review']),
            'anchor_count':mining['anchor_count'][str(n)],'gather_receipt':str(gp),
            'output_dir':str(output),'threads':4}
    key = entry['key']+'-mine-common-v3'
    sp = ROOT/'specs'/f'{key}.json';write(sp,spec)
    job = dict(id=key,argv=[str(REPO/'.venv/bin/python'),'-m','experiments.ranking_zoom_20261021.mine_triplets',str(sp)],
               threads=4,memory_gib=8,seconds=1200,gpu=False,disk_gib=.05,expected_outputs=[str(output/'receipt.json')])
    jp=ROOT/'specs'/f'{key}.job.json';write(jp,job)
    assert run_job(str(jp))['returncode']==0, key
    return output/'receipt.json'


def stage_fit(entry, arm, registration):
    short = 'control' if arm == 'matched_extra_training_control' else 'ranking'
    key = f"{entry['key']}-{short}-v1"
    triplet = ROOT/'triplets'/entry['key']/'receipt.json'
    spec = {**entry,'arm':arm,'registration_sha256':sha(ROOT/'reports/flat-ranking-registration-v1.json'),
            'parent_fit_sha256':sha(entry['parent_fit']),'parent_review_sha256':sha(entry['parent_review']),
            'triplet_receipt':str(triplet),'triplet_receipt_sha256':sha(triplet),
            'output_dir':str(ROOT/'research'/key)}
    sp=ROOT/'specs'/f'{key}.json';write(sp,spec)
    job=dict(id=key,argv=[str(REPO/'.venv/bin/python'),'-m','experiments.ranking_zoom_20261021.train_ranking',str(sp)],
             threads=4,memory_gib=24,seconds=1200 if entry['training_rows']==524288 else 2400,
             gpu=True,is_fit=True,disk_gib=.4,expected_outputs=[str(ROOT/'research'/key/'complete.json')])
    jp=ROOT/'specs'/f'{key}.job.json';write(jp,job)
    return key,jp


def review_fit(key):
    output = ROOT/'reports'/f'{key}-review.json'
    spec=dict(id=f'{key}-review',threads=2,memory_gib=4,seconds=600,gpu=False,disk_gib=.01,
              argv=[str(REPO/'.venv/bin/python'),'-m','experiments.ranking_zoom_20261021.review_ranking',key],
              expected_outputs=[str(output)])
    jp=ROOT/'specs'/f'{key}-review.job.json'
    if not output.exists():
        write(jp,spec)
        assert run_job(str(jp))['returncode']==0
    assert json.loads(output.read_text())['status']=='passed'
    if not (ROOT/'reports'/f'{key}-score-plan.json').exists():
        subprocess.run(['systemd-run','--user',f'--unit=score-{key}','--collect','--property=Type=exec',
                        f'--working-directory={REPO}',str(REPO/'.venv/bin/python'),'-m',
                        'experiments.ranking_zoom_20261021.correction_scores',key],check=True)


def main():
    registration=json.loads((ROOT/'reports/flat-ranking-registration-v1.json').read_text())
    registry=json.loads((ROOT/'reports/research-parent-registry-v1.json').read_text())
    progress=dict(status='waiting_for_common_2m_fit',completed=[],current=None)
    write(ROOT/'research-progress.json',progress)
    await_pass(ROOT/'reports/oa-2000000-N2-common-v3-review.json')
    for n in (524288,2000000):
        if n==2000000:
            # Qualification must complete before comparative research, and the
            # eighth common 2M development baseline must have passed scoring.
            await_pass(ROOT/'reports/common-2m-development-baseline-v1.json')
            for dataset in ('jina-fineweb-en','monet-dino-pca768','openalex-denseon'):
                for arm in ('control', 'ranking'):
                    await_pass(ROOT/'reports/score-reviews'/f'{dataset}-524288-{arm}-v1'/'review.json')
        for dataset in ('jina-fineweb-en','monet-dino-pca768','openalex-denseon'):
            entry=next(r for r in registry if r['dataset']==dataset and r['training_rows']==n)
            await_pass(Path(entry['parent_review']))
            stage_miner(entry,registration)
            for arm in registration['arm_names']:
                key,jp=stage_fit(entry,arm,registration)
                progress.update(status='running',current=key)
                write(ROOT/'research-progress.json',progress)
                assert run_job(str(jp))['returncode']==0, key
                review_fit(key)
                progress['completed'].append(key)
    progress.update(status='fits_reviewed_cpu_scoring_independent',current=None)
    write(ROOT/'research-progress.json',progress)
    deferred=json.loads((ROOT/'reports/correction-fit-queue-v3.json').read_text())['deferred_jobs']
    queue=ROOT/'reports/correction-fit-queue-v4.json'
    write(queue,dict(jobs=deferred,reason='dimension/size historical corrections after matched flat fits'))
    subprocess.run(['systemd-run','--user','--unit=basemap-correction-queue-v4','--collect','--property=Type=exec',
                    f'--working-directory={REPO}',str(REPO/'.venv/bin/python'),'-m',
                    'experiments.ranking_zoom_20261021.correction_queue','--queue',str(queue)],check=True)


if __name__ == '__main__':
    try:
        main()
    except BaseException as exc:
        write(ROOT/'research-queue-error.json',dict(error=repr(exc),utc=datetime.now(timezone.utc).isoformat()))
        raise
