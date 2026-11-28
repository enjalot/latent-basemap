"""Short reference-only relaxation inside an already selected hierarchy leaf."""
import numpy as np
from experiments.openalex_windows_20261024.joint_bh_core import initial_coordinates, layout
from .adaptive_reference_core import pack_cell, restrict_prefix, recall


def leaf_inputs(parent_neighbors, labels, leaf):
    selected, neighbors = restrict_prefix(parent_neighbors, labels, leaf)
    mapping = np.full(len(labels), -1, np.int32)
    mapping[selected] = np.arange(len(selected))
    # Keep the root's original source15 targets, including excluded targets.
    source = mapping[parent_neighbors[selected, 1:16]]
    return selected, neighbors[:, :16], source


def refine(parent_world, neighbors, transform, parent_population, lower, upper, seed, updates):
    assert updates in [0, 100, 250]
    assert len(parent_world) == len(neighbors) >= 16
    np.testing.assert_array_equal(neighbors[:, 0], np.arange(len(neighbors)))
    if updates == 0:
        # This is the exact original adaptive packing operation.
        return pack_cell(parent_world, lower, upper)
    initial, _ = initial_coordinates(parent_world, transform, parent_population, 'density')
    value = layout(initial, neighbors, seed, updates=updates)
    return pack_cell(value, lower, upper)
