"""Checkpoint / resume tests (tiny configuration, 1 thread, CPU, deterministic)."""

import json

import numpy as np
import pytest
import torch

from sbinn_ultradian import checkpoint as ck
from sbinn_ultradian.model import MEAL_Q_TRAIN, MEAL_T_TRAIN, X0, simulate
from sbinn_ultradian.sbinn import SimulatedInterruption, TrainConfig, train

T = np.arange(0.0, 1800.0, 30.0)
SIM = simulate(np.arange(0.0, 1800.0, 1.0))
IDX = np.r_[0, np.arange(15, 1785, 150), 1799]


def data():
    return dict(t_col=T, x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN,
                t_obs=IDX.astype(float), g_obs=SIM.x[IDX, 2], x1=SIM.x[-1])


def cfg(tmp, **kw):
    base = dict(stage1_iters=20, stage2_iters=30, log_every=5, threads=1, init="random",
                ckpt_dir=str(tmp), ckpt_every_iters=7, ckpt_every_seconds=1e9)
    base.update(kw)
    return TrainConfig(**base)


def final_payload(d):
    return ck.load(d / ck.FINAL)


def assert_same_state(a, b):
    for k in a["model"]:
        assert torch.equal(a["model"][k], b["model"][k]), k
    assert torch.equal(a["params"]["raw"], b["params"]["raw"])
    sa, sb = a["optimizer"]["state"], b["optimizer"]["state"]
    assert sa.keys() == sb.keys()
    for i in sa:
        for k in sa[i]:
            assert torch.equal(torch.as_tensor(sa[i][k]), torch.as_tensor(sb[i][k])), (i, k)
    assert a["scheduler"] == b["scheduler"]
    assert torch.equal(a["rng"]["torch"], b["rng"]["torch"])
    assert a["rng"]["numpy_generator"] == b["rng"]["numpy_generator"]
    # serialise so that NaN (forward runs log data = NaN) compares equal to NaN
    assert json.dumps(a["history"], sort_keys=True) == json.dumps(b["history"], sort_keys=True)
    assert a["runtime"]["steps_executed"] == b["runtime"]["steps_executed"]


def run_uninterrupted(tmp, **kw):
    d = tmp / "full"
    train(cfg(d, **kw), **data())
    return final_payload(d)


@pytest.mark.parametrize("stop", [(1, 13), (2, 0), (2, 3), (2, 17)])
def test_resume_is_bitwise_identical(tmp_path, stop):
    ref = run_uninterrupted(tmp_path)
    d = tmp_path / "resumed"
    with pytest.raises(SimulatedInterruption):
        train(cfg(d, stop_at=stop), **data())
    train(cfg(d), **data())
    res = final_payload(d)
    assert_same_state(ref, res)
    assert res["runtime"]["steps_executed"] == 20 + 30   # nothing skipped or repeated
    assert [s["resumed_from"] is not None for s in res["runtime"]["sessions"]] == [False, True]


def test_resume_with_scheduler_forward_mode(tmp_path):
    kw = dict(mode="ic", infer=(), stage1_iters=0, stage2_iters=40, lr_decay_every=9)
    fwd = dict(t_col=T, x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN)
    a = tmp_path / "a"
    train(cfg(a, **kw), **fwd)
    b = tmp_path / "b"
    with pytest.raises(SimulatedInterruption):
        train(cfg(b, stop_at=(2, 25), **kw), **fwd)
    train(cfg(b, **kw), **fwd)
    assert_same_state(final_payload(a), final_payload(b))
    assert final_payload(b)["scheduler"]["last_epoch"] == 40


def test_checkpointing_does_not_change_training(tmp_path):
    _, p1, h1 = train(cfg(None, ckpt_dir=None), **data())
    _, p2, h2 = train(cfg(tmp_path), **data())
    assert h1 == h2 and torch.equal(p1.raw, p2.raw)


def test_retention_keeps_three_periodic_and_never_touches_other_files(tmp_path):
    (tmp_path / "notes.txt").write_text("keep me")
    (tmp_path / "ckpt_periodic_something_else.pt").write_text("not ours")
    train(cfg(tmp_path), **data())
    names = sorted(p.name for p in tmp_path.iterdir())
    per = [n for n in names if ck.PERIODIC_RE.match(n)]
    assert len(per) == 3
    assert "notes.txt" in names and "ckpt_periodic_something_else.pt" in names
    assert ck.STAGE1_END in names and ck.FINAL in names
    assert not any(".tmp" in n for n in names)


def test_corrupted_checkpoint_is_rejected_and_skipped(tmp_path):
    ref = run_uninterrupted(tmp_path)
    d = tmp_path / "c"
    with pytest.raises(SimulatedInterruption):
        train(cfg(d, stop_at=(2, 25)), **data())
    newest = ck.candidates(d)[0]
    raw = bytearray(newest.read_bytes())
    raw[len(raw) // 2] ^= 0xFF
    newest.write_bytes(bytes(raw))
    with pytest.raises(ck.CheckpointError, match="SHA-256"):
        ck.load(newest)
    msgs = []
    train(cfg(d), **data(), log=msgs.append)
    assert any("skipping invalid checkpoint" in m for m in msgs)
    assert_same_state(ref, final_payload(d))   # fell back to an older valid checkpoint


def test_truncated_and_manifestless_checkpoints_rejected(tmp_path):
    with pytest.raises(SimulatedInterruption):
        train(cfg(tmp_path, stop_at=(2, 25)), **data())
    c = ck.candidates(tmp_path)
    c[0].write_bytes(c[0].read_bytes()[:100])
    with pytest.raises(ck.CheckpointError):
        ck.load(c[0])
    c[1].with_suffix(".json").unlink()
    with pytest.raises(ck.CheckpointError, match="missing"):
        ck.load(c[1])


def test_incompatible_checkpoint_rejected(tmp_path):
    with pytest.raises(SimulatedInterruption):
        train(cfg(tmp_path, stop_at=(2, 25)), **data())
    fp_other = dict(ck.load(ck.candidates(tmp_path)[0])["fingerprint"], lr=2e-3)
    with pytest.raises(ck.CheckpointError, match="incompatible"):
        ck.load(ck.candidates(tmp_path)[0], fp_other)
    # a run with different observations must not resume from these files
    d = data()
    d["g_obs"] = d["g_obs"] + 1.0
    msgs = []
    _, _, h = train(cfg(tmp_path), **d, log=msgs.append)
    assert any("incompatible" in m for m in msgs)
    assert h["it"][0] == 0 and h["stage"][0] == 1     # started from scratch


def test_manifest_records_hash(tmp_path):
    train(cfg(tmp_path), **data())
    man = json.loads((tmp_path / "ckpt_final.json").read_text())
    assert man["sha256"] == ck.sha256_bytes((tmp_path / ck.FINAL).read_bytes())
    assert man["stage"] == 2 and man["it"] == 30


# ---- extension of a finished run (Milestone 4) ---------------------------------------------
def test_extension_is_bitwise_identical_to_uninterrupted_longer_run(tmp_path):
    long = tmp_path / "long"
    train(cfg(long, stage2_iters=50), **data())
    short = tmp_path / "short"
    train(cfg(short, stage2_iters=30), **data())
    ext = tmp_path / "ext"
    msgs = []
    train(cfg(ext, stage2_iters=50, extend_from=str(short / ck.FINAL)), **data(), log=msgs.append)
    a, b = final_payload(long), final_payload(ext)
    assert_same_state(a, b)
    assert b["runtime"]["steps_executed"] == 20 + 50
    its = [(s, i) for s, i in zip(b["history"]["stage"], b["history"]["it"])]
    assert len(its) == len(set(its))                          # no duplicated log entries
    assert any("extending" in m for m in msgs)
    assert b["runtime"]["sessions"][-1]["extended_from"].endswith(ck.FINAL)
    assert final_payload(short)["it"] == 30                   # source run untouched


def test_extension_can_itself_be_interrupted_and_resumed(tmp_path):
    long = tmp_path / "long"
    train(cfg(long, stage2_iters=50), **data())
    short = tmp_path / "short"
    train(cfg(short, stage2_iters=30), **data())
    ext = tmp_path / "ext"
    with pytest.raises(SimulatedInterruption):
        train(cfg(ext, stage2_iters=50, extend_from=str(short / ck.FINAL), stop_at=(2, 44)), **data())
    train(cfg(ext, stage2_iters=50, extend_from=str(short / ck.FINAL)), **data())
    assert_same_state(final_payload(long), final_payload(ext))


def test_extension_refuses_changed_settings_or_non_final(tmp_path):
    short = tmp_path / "short"
    train(cfg(short, stage2_iters=30), **data())
    with pytest.raises(ck.CheckpointError, match="incompatible"):
        train(cfg(tmp_path / "e1", stage2_iters=50, lr=2e-3, extend_from=str(short / ck.FINAL)),
              **data())
    d = data()
    d["g_obs"] = d["g_obs"] + 1.0
    with pytest.raises(ck.CheckpointError, match="incompatible"):
        train(cfg(tmp_path / "e2", stage2_iters=50, extend_from=str(short / ck.FINAL)), **d)
    with pytest.raises(ck.CheckpointError, match="final"):
        train(cfg(tmp_path / "e3", stage2_iters=50, extend_from=str(short / ck.STAGE1_END)), **data())
    with pytest.raises(ck.CheckpointError, match="exceed"):
        train(cfg(tmp_path / "e4", stage2_iters=30, extend_from=str(short / ck.FINAL)), **data())


def test_gradient_logging_does_not_change_training(tmp_path):
    _, p1, h1 = train(cfg(None, ckpt_dir=None, log_every=1), **data())
    _, p2, h2 = train(cfg(None, ckpt_dir=None, log_every=1000), **data())
    assert torch.equal(p1.raw, p2.raw)
    assert len(h1["grad"]) == 30 and all(g[0] == 2 for g in h1["grad"])
