"""Count every supplied atlas row into a fixed grid and export a comparison PNG."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np

from prepare import ROOT, write_json


def main():
    root = ROOT / "supplied-atlas"
    receipt = json.loads((root / "complete.json").read_text())
    xy = np.load(root / "coordinates.f32.npy", mmap_mode="r")
    flags = np.load(root / "flags.u8.npy", mmap_mode="r")
    resolution = 1024
    all_rows = np.zeros(resolution * resolution, dtype=np.int64)
    publications = np.zeros_like(all_rows)
    for start in range(0, len(xy), 1_000_000):
        points = xy[start:start + 1_000_000]
        cell = np.minimum((points * resolution).astype(np.int64), resolution - 1)
        keys = cell[:, 1] * resolution + cell[:, 0]
        eligible = (flags[start:start + len(points)] & 3) == 1
        all_rows += np.bincount(keys, minlength=len(all_rows))
        publications += np.bincount(keys[eligible], minlength=len(all_rows))
    if all_rows.sum() != receipt["rows"] or publications.sum() != receipt["eligible_not_known_retracted"]:
        raise ValueError("Density does not conserve counts")
    counts = [all_rows.reshape(resolution, resolution), publications.reshape(resolution, resolution)]
    titles = [f"All {all_rows.sum():,} embedded records",
              f"{publications.sum():,} deduplicated publications"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), layout="constrained")
    norm = LogNorm(vmin=1, vmax=all_rows.max())
    for ax, density, title in zip(axes, counts, titles):
        img = ax.imshow(np.ma.masked_where(density == 0, density), origin="lower", extent=[0, 1, 0, 1],
                        norm=norm, cmap="viridis", interpolation="nearest")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Supplied atlas x")
        ax.set_ylabel("Supplied atlas y")
    fig.suptitle("OpenAlex DenseOn · supplied 2D atlas", fontsize=17)
    fig.colorbar(img, ax=axes, shrink=.7, label="Records per 1024 × 1024 cell (log scale)")
    fig.savefig(root / "atlas-density.png", dpi=150)
    plt.close(fig)
    stats = {"grid": [resolution, resolution], "atlas": receipt["atlas"],
             "note": "Density/coverage diagnostics, not neighborhood-quality scores. Publications exclude known retractions.",
             "populations": {}}
    for name, a in zip(["all_rows", "eligible_publications"], [all_rows, publications]):
        stats["populations"][name] = {"rows": int(a.sum()), "occupied_cells": int(np.count_nonzero(a)),
            "largest_cell_rows": int(a.max()), "largest_cell_fraction": float(a.max() / a.sum()),
            "top_1_percent_grid_cells_mass": float(np.partition(a, -10486)[-10486:].sum() / a.sum())}
    write_json(root / "density.json", stats)
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
