# SBINN for the ultradian glucose-insulin model

A PyTorch implementation of the systems-biology-informed neural network (SBINN) of
Yazdani, Lu, Raissi and Karniadakis, "Systems biology informed deep learning for inferring
parameters and hidden dynamics", PLoS Comput Biol 16(11): e1007575 (2020), applied to the
ultradian endocrine model of glucose-insulin interaction (Sturis et al. 1991).

* **Inverse problem (reproduction of the paper's setting):** the network recovers all six
  states and 17 (Test 1) or 20 (Test 2) model parameters from glucose measurements plus known
  initial and terminal states (see the table below). The inferred parameters are then used to
  forecast the response to an unseen meal at t = 2000 min.
* **Forward problem (an extension, not part of the published study):** all parameters are
  known; the network learns the six-state dynamics from the ODE residual, the known meal forcing
  and the initial condition only. The paper reports no standalone forward experiment for this
  model.

## Information available to the network

| Information | Forward problem | Inverse problem (Test 1 and Test 2) |
|---|---|---|
| Glucose measurements G(t_n) | none | 362 values: 360 random interior times plus t = 0 and t = 1799 min |
| Known initial state x(0), all six states | yes, imposed exactly | yes, imposed exactly |
| Known terminal state x(1799), all six states | no | **yes, imposed exactly** (the auxiliary data of Eq. 6 in the paper, implemented as a hard constraint as in the reference code) |
| Interior trajectories of Ip, Ii, h1, h2, h3 | not observed | not observed |
| Interior trajectory of G | not observed | observed only at the 362 sample times |
| Model parameters | all known | 17 (Test 1) or 20 (Test 2) inferred, the rest fixed at nominal values |
| Meal times, amounts and decay constant | known | times and amounts known; decay constant k inferred |

The inverse problem therefore uses more than glucose data: the full state of the unobserved
variables Ip, Ii, h1, h2 and h3 is given at the two end points of the training window.

## Parameter initialisation

Each inferred parameter p is bounded, p = lo + (hi - lo)(tanh(r) + 1)/2, and two initialisations
are provided:

* **Reference-centred (`--init center`):** r = 0, i.e. every parameter starts at the centre of its
  search range, as in the reference code. In this implementation 16 of the 17 Test 1 parameters
  then start exactly at their ground-truth values (only td starts 4.17% off). In the audited
  reference implementation 15 of 17 start at the ground truth to float32 precision, k starts
  0.40% off and td 4.17% off. Results from this setting are a replication of the reference setup
  and are not evidence that the parameters are identifiable.
* **Random (`--init random --seed s`):** each parameter starts uniformly in the inner 80% of its
  range. All search ranges contain the ground truth near their centre, so even this setting is
  informed by the true values.

## Reference implementation

Nominal values, units, search ranges and the training schedule were checked against the
authors' public code, `lu-group/sbinn@2d2639a` (Apache-2.0). That repository accompanies the 2023
book chapter by Daneker, Zhang, Karniadakis and Lu; it is not known to be the exact code used for
the 2020 paper. Differences between the paper, its supplement, that code and this implementation
are listed in `docs/audit/REFERENCE_COMPARISON.md`.

## Layout

```
src/sbinn_ultradian/model.py       ODE model, nominal parameters, reference solver
src/sbinn_ultradian/sbinn.py       network, bounded parameters, residual, two-stage training
src/sbinn_ultradian/evaluation.py  reference solutions, evaluation grids, metrics, residuals
scripts/run_experiment.py          one forward or inverse experiment -> results/<name>/
scripts/validate_forward.py        numerical-reference and forward-SBINN validation
scripts/make_figures.py            figures and parameter tables for finished runs
scripts/lanes.sh                   the experiment queue used for the reported runs
tests/                             deterministic CPU tests (no network access needed)
docs/audit/                        reference comparison, initialisation and validation reports
```

## Usage

```bash
uv sync
uv run pytest -q
uv run python scripts/run_experiment.py --name forward_ic --problem forward --iters 200000 --lr-decay-every 50000
uv run python scripts/validate_forward.py
uv run python scripts/run_experiment.py --name inv_t1_random_s0 --problem inverse --params test1 --init random --iters 600000
uv run python scripts/make_figures.py
```

If `import sbinn_ultradian` fails inside the environment (macOS can mark the editable-install
`.pth` file as hidden, and Python 3.12 then skips it), prefix commands with `PYTHONPATH=src`.

## References

* Yazdani A, Lu L, Raissi M, Karniadakis GE (2020). PLoS Comput Biol 16(11): e1007575.
* Sturis J, Polonsky KS, Mosekilde E, Van Cauter E (1991). Am J Physiol 260(5): E801-E809.
* Daneker M, Zhang Z, Karniadakis GE, Lu L (2023). In: Computational Modeling of Signaling
  Networks, Springer, 87-105. doi:10.1007/978-1-0716-3008-2_4.
* Reference implementation: github.com/lu-group/sbinn, commit 2d2639a (Apache-2.0).
