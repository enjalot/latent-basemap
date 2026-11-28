# Lookup-free request artifact

Each source has a separate frozen model under `gsv:/data2/latent-basemap-research/compact-20261107/serving/{openalex,monet}/`:

- `package.pt`: frozen C1 MSE coordinate heads, learned router, normalization and display frames.
- `map.py`: standalone inference code. It imports NumPy and PyTorch; it does not import the research harness or read its registrations.
- `summary.json`: actual file dependency bytes, singleton and batch64 timing passes, memory observations and exact replay checks.
- `cold.json`: fresh-process input/output and audit-hook record. All other `/data/` or `/data2/` file opens are rejected in this witness.

From a process with CUDA PyTorch available, import `CompactMap` from the source's `map.py`, construct `CompactMap('/absolute/path/to/package.pt')`, then call `coordinates, child_ids = model.place(canonical_vectors, level=64)` (or level16). Input is an `(N,768)` float32 matrix in the existing dataset's canonical embedding representation. Learned requests need no stable IDs, source neighbors or references. Caller embedding construction and MONET PCA preprocessing are outside the measured request.

The point function is frozen across2M/4M reference evaluation; population growth uses prefixes of the same saved4M coordinates and cannot move earlier coordinates. The discrete learned router can still introduce boundaries. The implementation evaluates a padded bank of16 parent networks, including for a singleton, so latency is specific to this implementation.

This artifact establishes a compact request function and its measured quality. It is not a promoted navigation product, a claim of reliable tight neighborhoods, or a single model transferred between datasets.
