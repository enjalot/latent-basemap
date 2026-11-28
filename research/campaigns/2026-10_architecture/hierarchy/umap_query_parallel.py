"""Parallelize independent query rows, preserving serial edge order within each."""
import numba
import numpy as np
from umap_frozen_transform import ul

sequential_epoch = ul._get_optimize_layout_euclidean_single_epoch_fn(parallel=False)


@numba.njit(parallel=True, fastmath=False, nogil=True, cache=True)
def query_epoch(head_embedding, tail_embedding, head, tail, n_vertices,
                epochs_per_sample, a, b, rng_state_per_sample, gamma, dim,
                move_other, alpha, epochs_per_negative_sample,
                epoch_of_next_negative_sample, epoch_of_next_sample, n,
                densmap_flag, dens_phi_sum, dens_re_sum, dens_re_cov,
                dens_re_std, dens_re_mean, dens_lambda, dens_R, dens_mu, dens_mu_tot):
    if move_other or densmap_flag:
        raise ValueError('Query parallelism requires fixed references and no densMAP state')
    for query in numba.prange(head_embedding.shape[0]):
        begin = np.searchsorted(head, query, side='left')
        end = np.searchsorted(head, query, side='right')
        # Keep the original query index, full head array, per-query RNG and exact
        # sequential edge order. Every mutable slice belongs to this query.
        sequential_epoch(head_embedding, tail_embedding, head[begin:end], tail[begin:end],
                         n_vertices, epochs_per_sample[begin:end], a, b, rng_state_per_sample,
                         gamma, dim, move_other, alpha, epochs_per_negative_sample[begin:end],
                         epoch_of_next_negative_sample[begin:end], epoch_of_next_sample[begin:end], n,
                         densmap_flag, dens_phi_sum, dens_re_sum, dens_re_cov, dens_re_std,
                         dens_re_mean, dens_lambda, dens_R, dens_mu, dens_mu_tot)
