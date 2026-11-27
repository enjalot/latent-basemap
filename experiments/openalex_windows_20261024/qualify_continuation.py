"""Dense affinity replay and an unchanged-objective optimizer continuation witness."""
from .common import *
from .affinity_continuation import probabilities, embed, schedule
from .cpu_layout import task as original_task
import numpy as np


def run():
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        rng = np.random.default_rng(35024)
        n = 128
        x = rng.normal(size=(n, 23))
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        sim = x@x.T
        np.fill_diagonal(sim, -np.inf)
        nearest = np.argsort(-sim, axis=1, kind='stable')[:, :90]
        indices = np.c_[np.arange(n), nearest].astype(np.int32)
        parent = rng.normal(size=(n, 2))
        checks = []
        for k in (15, 90):
            p = probabilities(indices, k)
            dense = np.zeros((n, n))
            for i in range(n):
                for j in nearest[i, :k]:
                    dense[i, j] += 1
                    dense[j, i] += 1
            dense /= dense.sum()
            np.testing.assert_array_equal(p.toarray(), dense)
            checks.append(dict(k=k, symmetric=True, probability_sum=float(p.sum())))
        out = ROOT/'data/qualification/round35'
        out.mkdir(parents=True)
        np.save(out/'parent.npy', parent)
        np.savez(out/'graph.npz', rows=np.arange(n), indices=indices, distances=np.zeros_like(indices, np.float32))
        original = original_task((str(out/'graph.npz'), str(out/'parent.npy'), 'tsne15_heavy', 42))[1]
        actual, trace = embed(indices, parent, 'fixed15', 42)
        np.testing.assert_array_equal(actual, original)
        for arm in ('mix15_90', 'anneal90_15'):
            value, detail = embed(indices, parent, arm, 42)
            assert np.isfinite(value).all() and np.any(value != original)
            assert detail[-1]['updates'] == 1000
            assert [d['broad_weight'] for d in detail] == schedule(arm)
        import importlib.metadata as metadata
        write(ROOT/'reports/round35-continuation-qualification-v1.json', dict(status='passed',
            dense_affinity_replay=checks, fixed_objective_chunked_optimizer_replays_original_bitwise=True,
            persistent_optimizer_momentum_and_gains=True, same1000updates_and_frozen_initialization=True,
            nonidentity_static_and_annealed_layouts=True,
            source=bind(Path(__file__)), core=bind(Path(__file__).with_name('affinity_continuation.py')),
            registration=bind(ROOT/'registrations/round35-v1.json'),
            environment={k: metadata.version(k) for k in ['numpy', 'scipy', 'openTSNE']}, completed_utc=now()))
        print('AFFINITY CONTINUATION QUALIFIED', flush=True)


if __name__ == '__main__':
    run()
