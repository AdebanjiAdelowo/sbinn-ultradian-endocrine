#!/bin/zsh
# Two sequential lanes of experiments (4 threads each). Usage: scripts/lanes.sh A|B
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV
R() { nice -n 10 uv run python scripts/run_experiment.py "$@"; }
if [[ $1 == A ]]; then
  R --name forward_ic --problem forward --iters 200000 --lr-decay-every 50000
  R --name inv_t1_random_s0 --problem inverse --params test1 --init random --seed 0 --iters 600000
  R --name inv_t1_random_s1 --problem inverse --params test1 --init random --seed 1 --iters 600000
else
  R --name inv_t1_center --problem inverse --params test1 --init center --iters 600000
  R --name inv_t2_random_s0 --problem inverse --params test2 --init random --seed 0 --iters 600000
fi
