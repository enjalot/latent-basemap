"""Use the frozen trainer unchanged for additional sampling arms and rungs."""
import argparse
import json
from pathlib import Path

from common import ROOT
from train import run


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--rows', type=int, required=True)
    p.add_argument('--dimension', type=int, choices=[2, 3], required=True)
    p.add_argument('--arm', choices=['uniform', 'cluster'], required=True)
    a = p.parse_args()
    print(json.dumps(run(a.root, a.rows, a.dimension, arm=a.arm)), flush=True)
