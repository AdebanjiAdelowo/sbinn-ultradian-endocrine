# Checkpoint recovery validation

Date: 2026-11-17. Code: `src/sbinn_ultradian/checkpoint.py`, `train()` in
`src/sbinn_ultradian/sbinn.py`, `scripts/run_experiment.py`. Evidence:
`tests/test_checkpoint.py` (11 tests) and `scripts/checkpoint_recovery_check.py`
(`results/validation/checkpoint/recovery_report.json`). All checks passed **before** the inverse
experiments were launched (recovery check finished 13:04, launch 13:06).

## 1. Design

| Requirement | Implementation |
|---|---|
| Contents | model `state_dict` (weights and the normalisation buffers x0, x1, output scale), bounded-parameter raw values, Adam state (`exp_avg`, `exp_avg_sq`, `step` for every tensor, param groups), StepLR state (if used), stage and iteration, RNG states (torch, the run's `numpy.Generator`, numpy global, Python `random`), full loss and parameter history, initial parameter values, cumulative training time, session list, optimiser step counter, configuration, a run fingerprint, normalisation constants (x0, x1, scale, t-scale, T0, T1) |
| Data identity | fingerprint holds SHA-256 hashes of $t_col$, x0, x1, meal times and amounts, observation times and values, the experiment-defining configuration fields, the thread count, the torch version and SHA-256 hashes of `model.py`, `sbinn.py`, `checkpoint.py` |
| Sampling state | training is full batch on fixed collocation points; observation indices come from `data_seed`; both are covered by the data hashes. There is no stochastic batch order to save. |
| Semantics | a checkpoint labelled (stage, it) holds the state **before** iteration `it` is computed; resume re-enters the loop at exactly `it` |
| Frequency | every 5,000 iterations or 300 s, whichever first (configurable); also at the stage-1/stage-2 transition (`ckpt_stage1_end.pt`) and at completion (`ckpt_final.pt`) |
| Atomic writes | serialise to memory, write to `<name>.tmp<pid>` in the same directory, flush, `fsync`, `os.replace`, `fsync` the directory; then the JSON manifest (SHA-256, size, schema, stage, iteration, fingerprint) is written the same way |
| Validity | a file is used only if the manifest exists, size and SHA-256 match, the schema version matches and the fingerprint equals the current run's |
| Recovery order | final > most advanced periodic > stage-transition; invalid files are logged and skipped, never deleted |
| Retention | after each periodic save, only files matching `^ckpt_periodic_s\d_it\d{7}\.pt$` (and their manifests) in the run's own `checkpoints/` directory are pruned to the newest 3; stage-transition and final files are never pruned; nothing else is touched |
| Runner safety | `results/<name>/config.json` is never overwritten; a different configuration under an existing name is refused; `train.log` is appended, with session markers |

The interrupted historical runs (`results/inv_t1_center`, `results/inv_t1_random_s0`) were
not touched; no state was reconstructed from their logs.

## 2. Arithmetic equivalence with the original trainer

Production problem size (1,800 collocation points, 362 observations, 17 parameters, random
initial values, seed 0), 200 + 400 iterations, 2 threads, each run in its own process:

| Comparison | Loss/parameter history | Final parameters |
|---|---|---|
| new trainer with checkpoints vs new trainer without | bitwise equal | bitwise equal |
| new trainer vs the trainer at commit `cb047fc` (used for all earlier runs) | bitwise equal | bitwise equal |

Checkpointing therefore does not change training, and runs made before and after it are
comparable.

## 3. Interrupted versus uninterrupted training

Same set-up (2 threads, checkpoints every 100 iterations). Every resumed run is compared with one
uninterrupted run through their final checkpoints.

| Scenario | Interruption | Resumed from | Model | Params | Adam tensors | Param groups | Scheduler | RNG | History | Iteration | Steps |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Network only (stage 1) | stage 1, it 130 | `s1_it0000100` | = | = | = | = | = | = | = | = | 600 = 600 |
| Across the stage transition | stage 2, it 10 | `ckpt_stage1_end` | = | = | = | = | = | = | = | = | 600 = 600 |
| Joint network + parameters | stage 2, it 275 | `s2_it0000200` | = | = | = | = | = | = | = | = | 600 = 600 |
| Process killed with SIGKILL (separate OS process, time-triggered checkpoints every 2 s) | killed about 1 s after a checkpoint | `s2_it0000186` | = | = | = | = | = | = | = | = | 600 = 600 |
| Newest checkpoint corrupted (one byte flipped) | stage 2, it 275 | rejected `s2_it0000200` (SHA-256 mismatch), fell back to `s2_it0000100` | = | = | = | = | = | = | = | = | 600 = 600 |
| Test 2 (20 parameters), joint | stage 2, it 275 | `s2_it0000200` | = | = | = | = | = | = | = | = | 600 = 600 |

"=" means bitwise equal (`torch.equal` for tensors, exact equality for Python objects,
serialised comparison for histories). The scheduler is exercised in the unit tests with a
StepLR (forward mode, decay every 9 iterations; interrupted at iteration 25; resumed state
`last_epoch` = 40 equal to the uninterrupted run). The data hashes of both runs were also equal.

**No skipped or repeated iterations.** The optimiser step counter equals 600 = 200 + 400 in
every resumed run (steps executed after the last checkpoint and lost at the interruption are not
counted, because the counter is restored from the checkpoint). The logged iteration numbers and
the Adam `step` values are identical to the uninterrupted run.

**SIGKILL leaves no partial files.** After the kill the checkpoint directory contained only
complete pairs (`.pt` + `.json`) and no `.tmp` files.

Bitwise equality is achieved without `torch.use_deterministic_algorithms` (reported `False`): on
the CPU backend with a fixed thread count, these operations are deterministic in practice. The
guarantee is therefore conditional on the same machine, torch version and thread count, which the
fingerprint enforces (a resume with a different thread count or torch version is refused).

## 4. Rejection of bad checkpoints (unit tests)

| Case | Result |
|---|---|
| Byte flipped | `CheckpointError: SHA-256 or size mismatch`; resume skips it and uses an older valid checkpoint |
| Truncated file | rejected (size/SHA-256) |
| Manifest missing | rejected ("checkpoint or manifest missing") |
| Different configuration (e.g. lr) | rejected ("incompatible run (fingerprint differs in ['lr'])") |
| Different observations (G + 1 mg) | all checkpoints rejected as incompatible; training starts from scratch |
| Retention | exactly 3 periodic files kept; stage-transition and final kept; an unrelated `notes.txt` and a non-matching `ckpt_periodic_something_else.pt` untouched; no `.tmp` left |
| Manifest | SHA-256 in the manifest equals the file's hash; final manifest stage 2, it 30 |

## 5. Cost

A checkpoint is 450 KB (Test 1) and takes 1.6 to 2.5 ms to write. Every 5,000 iterations
(about 100 s) this adds under 0.01% to the run time. Disk use per run: at most 3 periodic files
plus 2 others, about 2.3 MB.

## 6. Limitations

* The resume guarantee covers the same machine, thread count and library versions.
* The time-based trigger makes the iterations at which periodic files are written depend on
  wall time; this affects which file a resume starts from, never the trajectory.
* Checkpoints carry the source hashes; after any edit to `model.py`, `sbinn.py` or
  `checkpoint.py`, existing checkpoints are deliberately incompatible.
