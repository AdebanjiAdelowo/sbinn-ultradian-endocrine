"""Checkpoint recovery validation at the production problem size (1,800 collocation points,
362 glucose observations, 17 or 20 inferred parameters), short schedules.

Every training run executes in its own child process with the same thread count, so the
uninterrupted and the resumed runs see identical conditions. Writes
results/validation/checkpoint/recovery_report.json.

    PYTHONPATH=src .venv/bin/python scripts/checkpoint_recovery_check.py [baseline_dir]

baseline_dir (optional) holds sbinn_baseline/sbinn.py = src/sbinn_ultradian/sbinn.py at cb047fc,
used to show that the checkpoint-capable trainer performs the same arithmetic as the original.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "results" / "validation" / "checkpoint"
REPORT_NAME = os.environ.get("RECOVERY_REPORT", "recovery_report.json")
WORK = ROOT / "runs" / "_checkpoint_validation"     # scratch for this check only
THREADS = 2
S1, S2, LOG, CK_IT = 200, 400, 50, 100


def child(argv):
    """Run one training in this process. argv: json spec."""
    import numpy as np
    import torch
    spec = json.loads(argv)
    from run_experiment import make_data
    from sbinn_ultradian.model import MEAL_Q_TRAIN, MEAL_T_TRAIN, X0
    t, sim, idx, g = make_data(360, 0.0, 0)
    kw = dict(t_col=t, x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN, t_obs=t[idx], g_obs=g,
              x1=sim.x[-1])
    if spec.get("baseline"):
        sys.path.insert(0, spec["baseline"])
        from sbinn_baseline.sbinn import TrainConfig as BC, train as btrain
        from sbinn_ultradian.sbinn import TEST1_PARAMS
        c = BC(infer=TEST1_PARAMS, init="random", stage1_iters=S1, stage2_iters=S2,
               log_every=LOG, threads=THREADS, seed=0)
        _, p, h = btrain(c, **kw)
        torch.save({"history": h, "raw": p.raw.detach()}, spec["out"])
        return
    from sbinn_ultradian.sbinn import TEST1_PARAMS, TEST2_PARAMS, TrainConfig, train
    names = TEST2_PARAMS if spec.get("test2") else TEST1_PARAMS
    c = TrainConfig(infer=names, init="random", stage1_iters=S1, stage2_iters=S2, log_every=LOG,
                    threads=THREADS, seed=0, ckpt_dir=spec.get("ckpt_dir"),
                    ckpt_every_iters=spec.get("ck_it", CK_IT),
                    ckpt_every_seconds=spec.get("ck_s", 1e9),
                    stop_at=tuple(spec["stop_at"]) if spec.get("stop_at") else None,
                    extend_from=spec.get("extend_from"))
    if spec.get("s2"):
        c.stage2_iters = spec["s2"]
    msgs = []
    try:
        _, p, h = train(c, **kw, log=msgs.append)
    except Exception as e:  # SimulatedInterruption
        Path(spec["out"]).write_text(json.dumps({"interrupted": str(e), "log": msgs}))
        return
    torch.save({"history": h, "raw": p.raw.detach(), "log": msgs}, spec["out"])
    del np


def spawn(spec, wait=True):
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), OMP_NUM_THREADS=str(THREADS))
    env.pop("VIRTUAL_ENV", None)
    p = subprocess.Popen([sys.executable, __file__, "--child", json.dumps(spec)], env=env,
                         stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if wait:
        _, err = p.communicate()
        if p.returncode != 0:
            raise RuntimeError(err.decode()[-2000:])
    return p


def compare(a, b):
    """Bitwise comparison of two final checkpoint payloads; returns dict of booleans."""
    import torch
    res = {"model": all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"]),
           "params": torch.equal(a["params"]["raw"], b["params"]["raw"])}
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    res["optimizer"] = sa.keys() == sb.keys() and all(
        torch.equal(torch.as_tensor(sa[i][k]), torch.as_tensor(sb[i][k])) for i in sa for k in sa[i])
    res["optimizer_param_groups"] = a["optimizer"]["param_groups"] == b["optimizer"]["param_groups"]
    res["scheduler"] = a["scheduler"] == b["scheduler"]
    res["rng"] = (torch.equal(a["rng"]["torch"], b["rng"]["torch"])
                  and a["rng"]["numpy_generator"] == b["rng"]["numpy_generator"])
    res["history"] = json.dumps(a["history"], sort_keys=True) == json.dumps(b["history"], sort_keys=True)
    res["iteration_counter"] = (a["stage"], a["it"]) == (b["stage"], b["it"])
    res["optimizer_steps"] = a["runtime"]["steps_executed"] == b["runtime"]["steps_executed"]
    res["data_hashes"] = all(a["fingerprint"][k] == b["fingerprint"][k]
                             for k in ("t_col", "t_obs", "g_obs", "x0", "x1"))
    res["all_bitwise_equal"] = all(res.values())
    res["steps_a"], res["steps_b"] = a["runtime"]["steps_executed"], b["runtime"]["steps_executed"]
    return res


def main(baseline_dir=None):
    import torch
    from sbinn_ultradian import checkpoint as ck
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)
    OUT.mkdir(parents=True, exist_ok=True)
    report = {"threads": THREADS, "stage1_iters": S1, "stage2_iters": S2, "ckpt_every_iters": CK_IT,
              "torch": torch.__version__, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
    t0 = time.time()

    def fin(name):
        return ck.load(WORK / name / ck.FINAL)

    # reference: uninterrupted, with checkpointing
    spawn({"ckpt_dir": str(WORK / "full"), "out": str(WORK / "full.pt")})
    ref = fin("full")
    report["uninterrupted_steps"] = ref["runtime"]["steps_executed"]
    report["checkpoint_size_bytes"] = (WORK / "full" / ck.FINAL).stat().st_size

    # 0. same arithmetic as before checkpointing existed
    spawn({"ckpt_dir": None, "out": str(WORK / "nockpt.pt")})
    nock = torch.load(WORK / "nockpt.pt", weights_only=False)
    def base_keys(h):   # the baseline trainer has no gradient log
        return {k: v for k, v in h.items() if k != "grad"}
    eq0 = {"history_equal_ckpt_vs_nockpt": json.dumps(nock["history"], sort_keys=True)
           == json.dumps(ref["history"], sort_keys=True),
           "params_equal_ckpt_vs_nockpt": torch.equal(nock["raw"], ref["params"]["raw"])}
    if baseline_dir:
        spawn({"baseline": baseline_dir, "out": str(WORK / "baseline.pt")})
        base = torch.load(WORK / "baseline.pt", weights_only=False)
        eq0["history_equal_cb047fc_vs_new"] = json.dumps(base_keys(base["history"]), sort_keys=True) == \
            json.dumps(base_keys(ref["history"]), sort_keys=True)
        eq0["params_equal_cb047fc_vs_new"] = torch.equal(base["raw"], ref["params"]["raw"])
    report["equivalence_with_original_trainer"] = eq0

    # 1-3. simulated interruption at several points, then resume in a new process
    scen = {"network_only_stage1_it130": [1, 130], "stage_transition_stage2_it10": [2, 10],
            "joint_stage2_it275": [2, 275]}
    report["interrupt_resume"] = {}
    for name, stop in scen.items():
        d = WORK / name
        spawn({"ckpt_dir": str(d), "stop_at": stop, "out": str(WORK / f"{name}_a.json")})
        left = sorted(p.name for p in d.iterdir() if p.suffix == ".pt")
        spawn({"ckpt_dir": str(d), "out": str(WORK / f"{name}_b.pt")})
        log = torch.load(WORK / f"{name}_b.pt", weights_only=False)["log"]
        r = compare(ref, fin(name))
        r.update({"checkpoints_at_interruption": left, "resume_log": log})
        report["interrupt_resume"][name] = r

    # 4. real process termination (SIGKILL) with time-based checkpoints
    d = WORK / "sigkill"
    p = spawn({"ckpt_dir": str(d), "ck_it": 10**6, "ck_s": 2.0, "out": str(WORK / "sk_a.pt")},
              wait=False)
    deadline, killed_at = time.time() + 600, None
    while time.time() < deadline:
        c = [q for q in ck.candidates(d) if ck.PERIODIC_RE.match(q.name)
             and int(ck.PERIODIC_RE.match(q.name).group(1)) == 2] if d.exists() else []
        if c and p.poll() is None:
            time.sleep(1.0)            # let it run past the checkpoint, then kill hard
            os.kill(p.pid, signal.SIGKILL)
            p.wait()
            killed_at = sorted(q.name for q in d.iterdir())
            break
        if p.poll() is not None:
            break
        time.sleep(0.2)
    spawn({"ckpt_dir": str(d), "ck_it": 10**6, "ck_s": 2.0, "out": str(WORK / "sk_b.pt")})
    log = torch.load(WORK / "sk_b.pt", weights_only=False)["log"]
    r = compare(ref, fin("sigkill"))
    r.update({"files_after_kill": killed_at, "resume_log": log, "killed": killed_at is not None,
              "tmp_files_left": [n for n in (killed_at or []) if ".tmp" in n]})
    report["sigkill_resume"] = r

    # 5. corruption: flip a byte in the newest checkpoint, resume must fall back
    d = WORK / "corrupt"
    spawn({"ckpt_dir": str(d), "stop_at": [2, 275], "out": str(WORK / "co_a.json")})
    newest = ck.candidates(d)[0]
    raw = bytearray(newest.read_bytes())
    raw[len(raw) // 3] ^= 0x01
    newest.write_bytes(bytes(raw))
    try:
        ck.load(newest)
        rejected = False
    except ck.CheckpointError as e:
        rejected = str(e)
    spawn({"ckpt_dir": str(d), "out": str(WORK / "co_b.pt")})
    log = torch.load(WORK / "co_b.pt", weights_only=False)["log"]
    r = compare(ref, fin("corrupt"))
    r.update({"corrupted_file": newest.name, "rejected": rejected, "resume_log": log})
    report["corrupted_newest_checkpoint"] = r

    # 6. Test 2 (20 parameters): joint interruption
    spawn({"ckpt_dir": str(WORK / "t2_full"), "test2": True, "out": str(WORK / "t2a.pt")})
    d = WORK / "t2_resumed"
    spawn({"ckpt_dir": str(d), "test2": True, "stop_at": [2, 275], "out": str(WORK / "t2b.json")})
    spawn({"ckpt_dir": str(d), "test2": True, "out": str(WORK / "t2c.pt")})
    report["test2_joint_stage2_it275"] = compare(fin("t2_full"), fin("t2_resumed"))

    # 7. extension of a finished shorter run (200 + 250) to 200 + 400, compared with `ref`
    spawn({"ckpt_dir": str(WORK / "short"), "s2": 250, "out": str(WORK / "short.pt")})
    spawn({"ckpt_dir": str(WORK / "extended"), "extend_from": str(WORK / "short" / ck.FINAL),
           "out": str(WORK / "extended.pt")})
    r = compare(ref, fin("extended"))
    r["log"] = torch.load(WORK / "extended.pt", weights_only=False)["log"]
    report["extension_250_to_400"] = r

    # checkpoint write cost
    ts = []
    pl = fin("full")
    for i in range(5):
        a = time.perf_counter()
        ck.save(WORK / "timing" / f"ckpt_periodic_s2_it{i:07d}.pt", pl)
        ts.append(time.perf_counter() - a)
    report["checkpoint_write_seconds"] = ts
    report["wall_s"] = time.time() - t0
    (OUT / REPORT_NAME).write_text(json.dumps(report, indent=1, default=str))
    summary = {k: (v.get("all_bitwise_equal") if isinstance(v, dict) and "all_bitwise_equal" in v
                   else v) for k, v in report.items() if k != "interrupt_resume"}
    summary["interrupt_resume"] = {k: v["all_bitwise_equal"] for k, v in report["interrupt_resume"].items()}
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--child":
        child(sys.argv[2])
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else None)
