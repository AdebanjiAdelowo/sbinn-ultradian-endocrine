#!/bin/zsh
# Milestone 3 inverse experiments A-D (protocol: docs/audit/INVERSE_EXPERIMENT_PROTOCOL.md).
# Each run is an independent process (4 threads, nice 10). Re-running this script resumes
# any interrupted run from its latest valid checkpoint; finished runs are not retrained.
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV
export PYTHONPATH=src
R() { nohup nice -n 10 .venv/bin/python scripts/run_experiment.py "$@" > "runs/$2.out" 2>&1 & }
mkdir -p runs
R --name m3A_t1_center    --problem inverse --params test1 --init center --iters 600000
R --name m3B_t1_random_s0 --problem inverse --params test1 --init random --seed 0 --iters 600000
R --name m3C_t1_random_s1 --problem inverse --params test1 --init random --seed 1 --iters 600000
R --name m3D_t2_random_s0 --problem inverse --params test2 --init random --seed 0 --iters 600000
