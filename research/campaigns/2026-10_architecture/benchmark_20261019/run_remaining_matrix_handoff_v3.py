"""Run the qualified handoff logic with a fresh capture directory."""
from pathlib import Path

from . import stage_remaining_matrix_handoff_v2 as handoff

handoff.OUT = Path('/data2/latent-basemap-research/benchmark-20261019/reports/remaining-matrix-handoff-20261020T1250Z-v3')


if __name__ == '__main__':
    handoff.main()
