#!/bin/bash
# Round 3 driver: after U3, run the V1 self-check, then U4, then X1 (one GPU job at a time).
set -u
R=/home/enjalot/code/latent-basemap/experiments/plato_20261126
wait_unit() { while systemctl --user is-active -q "$1"; do sleep 10; done; }
wait_unit r3-u3
$R/r3_run.sh r3-check-v1 1800 40G experiments/plato_20261126/r3_check_v1.py; sleep 5; wait_unit r3-check-v1
$R/r3_run.sh r3-u4 5400 90G experiments/plato_20261126/r3_u4.py; sleep 5; wait_unit r3-u4
$R/r3_run.sh r3-x1 3600 90G experiments/plato_20261126/r3_x1.py; sleep 5; wait_unit r3-x1
echo chain done
