"""Check inverse chart units, density scaling and normal-phase optimization."""
from .common import *
from .joint_warm_core import initial_coordinates, layout
import numpy as np


def run():
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        rng = np.random.default_rng(40024)
        local = rng.normal(size=(128, 2))*12
        transform = dict(scale=.023, world_center=[12., -7.], local_center=[.2, .7])
        world = np.array(transform['world_center'])+(local-np.array(transform['local_center']))*transform['scale']
        warm, factor = initial_coordinates(world, transform, 256, 'warm')
        expected = local-local.mean(axis=0)
        np.testing.assert_allclose(warm, expected, atol=1e-12, rtol=0)
        density, factor = initial_coordinates(world, transform, 256, 'density')
        np.testing.assert_allclose(density, expected/np.sqrt(2), atol=1e-12, rtol=0)
        assert factor == np.sqrt(.5)
        translated = world+np.array([13., -11.])
        changed = dict(transform, world_center=np.array(transform['world_center'])+[13., -11.])
        np.testing.assert_allclose(initial_coordinates(translated, changed, 256, 'density')[0], density, atol=1e-12, rtol=0)
        x = rng.normal(size=(128, 23))
        distance = np.sum((x[:, None]-x[None])**2, axis=2)
        order = np.argsort(distance, axis=1, kind='stable')[:, :91]
        np.testing.assert_array_equal(order[:, 0], np.arange(128))
        from scipy.sparse import csr_matrix
        from openTSNE import TSNEEmbedding, affinity
        dense = np.zeros((128, 128))
        for row in range(128):
            dense[row, order[row, 1:16]] = 1
        dense += dense.T.copy()
        aff = affinity.PrecomputedAffinities(csr_matrix(dense), normalize=True)
        expected = np.asarray(TSNEEmbedding(density, aff, n_jobs=1, random_state=42, dof=.7,
            negative_gradient_method='fft').optimize(250, exaggeration=1., momentum=.8), np.float32)
        actual = layout(density, order, 42)
        np.testing.assert_array_equal(actual, expected)
        assert np.any(actual != density)
    write(ROOT/'reports/round40-warm-qualification-v1.json', dict(status='passed',
        inverse_packing_units_and_translation_checked=True, density_scale_sqrt_population_ratio=True,
        independent_dense_affinity_normal_phase_bitwise=True, updates=250, exaggeration=1., momentum=.8,
        core=bind(Path(__file__).with_name('joint_warm_core.py')), source=bind(Path(__file__)),
        registration=bind(ROOT/'registrations/round40-v1.json'), completed_utc=now()))
    print('WARM JOINT LAYOUT QUALIFIED', flush=True)


if __name__ == '__main__':
    run()
