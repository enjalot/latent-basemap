"""Workstation (gsv) paths the 2026-11 recipe campaigns used. Moved out of basemap.recipe.config so the package
holds no machine paths; only campaign scripts import this."""
from pathlib import Path

RESEARCH_ROOT = Path('/data2/latent-basemap-research')
MACHINE_DEFAULTS = {
    'frozen_update_settings': RESEARCH_ROOT / 'local-surgery-20261123' / 'frozen-settings-r6-outskirts.json',
    'frozen_update_settings_r5': RESEARCH_ROOT / 'local-surgery-20261123' / 'frozen-settings-r5.json',
    'monet_pca_model': Path('/data2/monet/random-dino-6m/pca768-model.npz'),
    'monet_top_network': RESEARCH_ROOT / 'ruler-20261109/h/h2/monet/fits/monet-n6000000-w2048-d3-s42/model-u650874.pt',
    'monet_104m_build': RESEARCH_ROOT / 'ruler-20261109/n/monet-104m',
    'monet_19m_build': RESEARCH_ROOT / 'ruler-20261109/m/hunt-monet',
    'surgery_t0_state': RESEARCH_ROOT / 'local-surgery-20261123/t0_monet19m',
    'python_main': RESEARCH_ROOT / 'ruler-20261109/env/oct/bin/python',
    'python_emeans': RESEARCH_ROOT / 'ruler-20261109/env/emeans/bin/python',
    'scratch': RESEARCH_ROOT / 'recipe-canonical-20261127',
}
"""Where the validated artifacts live on the workstation the campaigns ran on. ``python_main`` has
numpy, torch, scipy, scikit-learn and threadpoolctl; ``python_emeans`` has a faiss build that ships
``faiss.contrib.e_means`` (the ``levels`` step needs it; the other steps do not)."""


