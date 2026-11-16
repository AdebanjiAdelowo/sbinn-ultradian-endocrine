# SBINN for the ultradian glucose-insulin model

A PyTorch reproduction of the systems-biology-informed neural network (SBINN) of
Yazdani, Lu, Raissi and Karniadakis, "Systems biology informed deep learning for inferring
parameters and hidden dynamics", PLoS Comput Biol 16(11): e1007575 (2020), applied to the
ultradian endocrine model of glucose-insulin interaction (Sturis et al. 1991).

* **Forward problem:** all parameters known; the network learns the six-state dynamics from
  the ODE residual and the initial condition alone.
* **Inverse problem:** only glucose G is observed (360 scattered samples over 0 to 1800 min);
  the network recovers all six states and 17 (Test 1) or 20 (Test 2) model parameters, which
  are then used to forecast the response to an unseen meal at t = 2000 min.

## Layout

```
src/sbinn_ultradian/model.py   ODE model, nominal parameters, high-accuracy reference solver
src/sbinn_ultradian/sbinn.py   network, bounded parameters, residual, two-stage training
scripts/run_experiment.py      one forward or inverse experiment -> results/<name>/
scripts/make_figures.py        figures and parameter tables for finished runs
scripts/lanes.sh               the experiment queue used for the reported runs
tests/                         deterministic CPU tests (no network access needed)
```

## Usage

```bash
uv sync
uv run pytest -q
uv run python scripts/run_experiment.py --name forward_ic --problem forward --iters 200000 --lr-decay-every 50000
uv run python scripts/run_experiment.py --name inv_t1_random_s0 --problem inverse --params test1 --init random --iters 600000
uv run python scripts/make_figures.py
```

## References

* Yazdani A, Lu L, Raissi M, Karniadakis GE (2020). PLoS Comput Biol 16(11): e1007575.
* Sturis J, Polonsky KS, Mosekilde E, Van Cauter E (1991). Am J Physiol 260(5): E801-E809.
* Reference implementation: github.com/lu-group/sbinn (Apache-2.0).
