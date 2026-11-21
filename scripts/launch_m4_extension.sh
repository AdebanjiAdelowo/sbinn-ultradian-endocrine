#!/bin/zsh
# Milestone 4 controlled extension of Experiment B (docs/audit/CONVERGENCE_ANALYSIS.md §2).
# Block 1: 600k -> 700k stage-2 iterations. Block 2 (to 800k) only if the pre-registered
# progress rule is met:  scripts/launch_m4_extension.sh 2
# Uses the isolated environment outside iCloud; re-running resumes from the latest checkpoint.
cd "$(dirname "$0")/.."
unset VIRTUAL_ENV PYTHONPATH
PY=$HOME/.virtualenvs/sbinn-ultradian-endocrine/bin/python
COMMON=(--problem inverse --params test1 --init random --seed 0)
if [[ ${1:-1} == 1 ]]; then
  nohup nice -n 10 $PY scripts/run_experiment.py --name m4B_ext700k "${COMMON[@]}" --iters 700000 \
    --extend-from runs/m3B_t1_random_s0/checkpoints/ckpt_final.pt > runs/m4B_ext700k.out 2>&1 &
else
  nohup nice -n 10 $PY scripts/run_experiment.py --name m4B_ext800k "${COMMON[@]}" --iters 800000 \
    --extend-from runs/m4B_ext700k/checkpoints/ckpt_final.pt > runs/m4B_ext800k.out 2>&1 &
fi
