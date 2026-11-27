"""The canonical recipe: a chained 3D map of a large embedding collection, its score, and its updates.

Steps (see README.md at the repository root for parameters, costs and limits):

  levels   spherical e-means centroid levels, coarse to fine        basemap.recipe.centroids
  top      3D positions for the coarsest level (a trained network)  basemap.recipe.build
  chain    each finer level placed among its 15 nearest coarser     basemap.recipe.place / build
  rows     each row placed among its 15 nearest finest centroids    basemap.recipe.place / build
  score    the wider score and B15                                  basemap.recipe.score
  rooms    room cut, statistics, spacing, balance                   basemap.recipe.rooms
  update   local surgery: add a batch without moving existing rows  basemap.recipe.update

Command line: ``python -m basemap.recipe <step> ...``.

Every function here was moved out of the experiment script that produced the reported numbers; the
experiment scripts now import from this package. Each docstring names the script it came from and
the campaign report that validated it. Report paths are relative to the companion notes repository
(latent-labs). Nothing in this package imports from ``experiments/``.

Submodules are imported lazily so that the ``levels`` step can run in an environment that has only
numpy, torch and faiss.
"""

KS = (15, 100, 400, 2000, 10000)
"""Neighbourhood sizes of the wider score."""
