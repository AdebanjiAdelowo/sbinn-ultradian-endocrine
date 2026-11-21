# Forward experiment: reproducibility assessment

Date: 2026-11-16/17. Subject: `forward_ic` (`results/forward_ic/`, `runs/forward_ic/final.pt`).

## 1. Provenance

| Item | Value | How verified |
|---|---|---|
| Code | commit `cb047fc` (2026-11-16 18:17:17 +0100) | every source file (`model.py`, `sbinn.py`, `run_experiment.py`, `lanes.sh`) was last modified at or before 18:15:55, before the run started (config written 18:15:57); `git diff cb047fc -- src scripts tests` was empty when Milestone 2 began. The run started about 80 s before the commit, so the working tree, not the commit object, was executed; content is identical. |
| Command | `scripts/lanes.sh A`, first line: `nice -n 10 uv run python scripts/run_experiment.py --name forward_ic --problem forward --iters 200000 --lr-decay-every 50000` | `lanes.sh`, `config.json` |
| Configuration | mode `ic`, infer none, 200,000 Adam iterations, lr $10^{-3}$ halved every 50,000, ODE weights [1, 1, 0.01, 1, 1, 1], collocation $t=0,\ldots,1799$ (step 1), seed 0, 4 threads | `config.json` |
| Seeds | `torch.manual_seed(0)` (network init); `numpy.default_rng(0)` (unused in the forward branch) | `sbinn.py::train` |
| Environment | project `.venv`, CPython 3.12.2 (base interpreter `/opt/anaconda3/bin`, packages isolated), torch 2.15.0, numpy 2.5.5, scipy 1.18.1, matplotlib 3.11.2; `uv.lock` committed | `.venv/pyvenv.cfg`, runtime versions |
| Hardware | Apple M3 Pro, CPU only, float32 | `sysctl`; code |
| Runtime | 2,555 s wall (12.8 ms/iteration) while an inverse run shared the CPU | `summary.json` |
| Checkpoint | `runs/forward_ic/final.pt`, 140 KB, SHA-256 `d4521d329c9da2802df4bf2259d6e85f8c6a0410329760d219b67f7947205cca`; final iterate only | file |
| History | `history.json`: 201 entries (every 1,000 iterations), per-state ODE loss | file |

## 2. Checks performed

| Check | Result |
|---|---|
| Checkpoint reload: rebuild `SBINN(mode="ic")`, `load_state_dict(strict=True)`, predict on $t=0,\ldots,1799$ and compare with the stored `nn_prediction.npy` | identical (max abs difference 0.0) |
| Short replay: first 2,000 iterations with the identical configuration and 4 threads (`scripts/forward_replay_check.py`) | per-state losses **bitwise equal** to `history.json` at iterations 0, 1,000 and 2,000; 9.2 ms/iteration on an otherwise idle CPU; 18 s |
| Information audit (no data, no terminal state, no inferred parameters) | confirmed, see MILESTONE_2_FORWARD_VALIDATION.md §2 |

The replay shows the training is deterministic for the same machine, library versions and
thread count over its first 1% of iterations. Bitwise reproduction of the full 200,000
iterations was not tested; it is expected but not guaranteed (non-associative float32
reductions could diverge if the thread schedule changes).

## 3. Reproducibility issues found

| ID | Severity | Issue | Recommendation |
|---|---|---|---|
| RP1 | Medium | **Checkpoints are written only at the end of a run.** The 20:54 reboot killed both inverse runs (at 550,000/600,000 and 380,000/600,000 iterations), and nothing beyond the partial `train.log` survived. | Save a checkpoint (model, parameters, both Adam states, iteration counter) every N iterations and support resume. Needs approval (changes the runner). |
| RP2 | Medium | The editable install is ignored because every `.pth` file in `.venv/lib/python3.12/site-packages` carries the macOS `hidden` flag, and Python 3.12.2's `site.py` (lines 176 to 179) skips hidden `.pth` files. `uv run python` cannot import `sbinn_ultradian` without `PYTHONPATH=src`. The flag was set after setup (the editable install worked at 18:04). | `chflags nohidden .venv/lib/python3.12/site-packages/*.pth` (approval needed; touches the venv), or add `pythonpath = ["src"]` to pytest config. Workaround used here: `PYTHONPATH=src`. |
| RP3 | Low | `config.json` of a forward run records fields that the forward branch ignores (`params`, `init`, `stage1`, `n_obs`, `w_data`), and the runner writes an unused `glucose_observations.csv`. | Record only the effective configuration, and skip the observation file for forward runs. |
| RP4 | Low | The run's wall time depends on concurrent load (12.8 vs 9.2 ms/iteration). | Report runtime together with the concurrent load, or rerun timings in isolation. |
| RP5 | Low | Results and checkpoints are not under version control (`results/` untracked, `runs/` ignored). | Decide what to commit (summaries, CSV, figures) and archive the checkpoint with its hash. |

## 4. Proposed additional forward runs (not launched)

| Run | Configuration | Purpose |
|---|---|---|
| `forward_ic_s1` | identical to `forward_ic`, `--seed 1` | seed-to-seed variability of every metric in MILESTONE_2_FORWARD_VALIDATION.md |
| `forward_ic_s2` | identical, `--seed 2` | idem; with seed 0 gives n = 3 |

Command (each): `PYTHONPATH=src nice -n 10 .venv/bin/python scripts/run_experiment.py --name forward_ic_s<k> --problem forward --iters 200000 --lr-decay-every 50000 --seed <k>`,
followed by `scripts/validate_forward.py` adapted to take the run name (currently hard-coded to
`forward_ic`).

Estimated cost (from measured 9.2 ms/iteration idle and 12.8 ms/iteration under load):

| Mode | Wall time | CPU | Memory | Disk |
|---|---|---|---|---|
| sequential, 4 threads each | $2 \times 31$ min $\approx 62$ min | $\approx 4$ thread-hours | < 1 GB | < 1 MB per run |
| concurrent, 4 threads each | $\approx 43$ min | $\approx 6$ thread-hours (contention) | < 2 GB | < 1 MB per run |

Expected scientific benefit: separates structural features (the meal-kink error, expected to be
seed-independent because it is set by the smooth network) from optimisation noise (interior
errors around $10^{-4}$). Without them, the forward accuracy is a single-seed result. Benefit is
moderate: the forward problem is not the paper's main claim, so these runs are lower priority
than relaunching the inverse runs with checkpointing.

## 5. Resources consumed in Milestone 2

| Activity | Cost |
|---|---|
| `validate_forward.py` (run 4 times during development) | 15 to 40 s wall each; 34 s CPU, 0.57 GB peak for one run |
| Determinism replay (2,000 iterations, 4 threads) | 18 s |
| Exploratory solver and residual checks | about 1 min CPU in total |
| Test suite (22 tests) | 4 s |
| Disk | `results/validation/` 2.8 MB |
| Training | none beyond the replay; no inverse runs started |
