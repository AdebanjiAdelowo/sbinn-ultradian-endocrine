"""Fault-tolerant checkpoints for SBINN training.

File layout inside a run's checkpoint directory (nothing else in that directory is ever
modified or deleted):

    ckpt_periodic_s<stage>_it<iteration:07d>.pt   (+ .json manifest)  latest KEEP_PERIODIC kept
    ckpt_stage1_end.pt                             (+ .json)           stage transition
    ckpt_final.pt                                  (+ .json)           normal completion

A checkpoint is written to a temporary file in the same directory, flushed and fsynced, then
atomically renamed. Its SHA-256 is stored in a manifest written the same way afterwards. A
checkpoint is valid only if the manifest exists, the hash matches, the schema version matches
and the run fingerprint (configuration, data hashes, source hashes) matches the current run.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

SCHEMA_VERSION = 1
KEEP_PERIODIC = 3
PERIODIC_RE = re.compile(r"^ckpt_periodic_s(\d)_it(\d{7})\.pt$")
STAGE1_END = "ckpt_stage1_end.pt"
FINAL = "ckpt_final.pt"


class CheckpointError(RuntimeError):
    """Raised for corrupted, incomplete or incompatible checkpoints."""


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def array_hash(a) -> str | None:
    if a is None:
        return None
    a = np.ascontiguousarray(np.asarray(a, dtype=np.float64))
    return sha256_bytes(a.tobytes() + str(a.shape).encode())


def source_hashes() -> dict:
    here = Path(__file__).resolve().parent
    return {f: sha256_bytes((here / f).read_bytes()) for f in ("model.py", "sbinn.py", "checkpoint.py")}


def _fsync_dir(d: Path):
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _atomic_write(path: Path, data: bytes):
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    _fsync_dir(path.parent)


def save(path: Path, payload: dict):
    """Atomically write checkpoint + manifest. Returns the SHA-256 of the checkpoint."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    torch.save(payload, buf)
    data = buf.getvalue()
    digest = sha256_bytes(data)
    _atomic_write(path, data)
    manifest = {"file": path.name, "sha256": digest, "bytes": len(data),
                "schema": SCHEMA_VERSION, "stage": payload["stage"], "it": payload["it"],
                "fingerprint": payload["fingerprint"]}
    _atomic_write(path.with_suffix(".json"), json.dumps(manifest, indent=1).encode())
    return digest


def load(path: Path, fingerprint: dict | None = None) -> dict:
    """Load and verify a checkpoint. Raises CheckpointError if it is not valid."""
    path = Path(path)
    man_path = path.with_suffix(".json")
    if not path.exists() or not man_path.exists():
        raise CheckpointError(f"{path.name}: checkpoint or manifest missing")
    try:
        man = json.loads(man_path.read_text())
    except Exception as e:  # noqa: BLE001
        raise CheckpointError(f"{path.name}: unreadable manifest ({e})") from e
    data = path.read_bytes()
    if len(data) != man.get("bytes") or sha256_bytes(data) != man.get("sha256"):
        raise CheckpointError(f"{path.name}: SHA-256 or size mismatch (corrupted or truncated)")
    if man.get("schema") != SCHEMA_VERSION:
        raise CheckpointError(f"{path.name}: schema {man.get('schema')} != {SCHEMA_VERSION}")
    payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)
    if fingerprint is not None and payload.get("fingerprint") != fingerprint:
        diff = sorted(k for k in set(fingerprint) | set(payload.get("fingerprint", {}))
                      if fingerprint.get(k) != payload.get("fingerprint", {}).get(k))
        raise CheckpointError(f"{path.name}: incompatible run (fingerprint differs in {diff})")
    return payload


def candidates(ckpt_dir: Path):
    """Checkpoint files in resume order: final, latest periodic first, stage-transition."""
    ckpt_dir = Path(ckpt_dir)
    if not ckpt_dir.exists():
        return []
    per = sorted(((int(m.group(1)), int(m.group(2)), p) for p in ckpt_dir.iterdir()
                  if (m := PERIODIC_RE.match(p.name))), reverse=True)
    out = []
    if (ckpt_dir / FINAL).exists():
        out.append(ckpt_dir / FINAL)
    out += [p for _, _, p in per]
    if (ckpt_dir / STAGE1_END).exists():
        out.append(ckpt_dir / STAGE1_END)
    # resume from the most advanced state among periodic and stage-transition files
    return sorted(out, key=lambda p: _progress(p), reverse=True)


def _progress(p: Path):
    if p.name == FINAL:
        return (9, 10**9)
    if p.name == STAGE1_END:
        return (2, -1)  # start of stage 2, before any stage-2 periodic checkpoint
    m = PERIODIC_RE.match(p.name)
    return (int(m.group(1)), int(m.group(2)))


def latest_valid(ckpt_dir: Path, fingerprint: dict, log=None):
    """Return (payload, path) of the most advanced valid checkpoint, or (None, None).
    Invalid files are reported (never deleted) and skipped."""
    for p in candidates(ckpt_dir):
        try:
            return load(p, fingerprint), p
        except CheckpointError as e:
            if log:
                log(f"skipping invalid checkpoint: {e}")
    return None, None


def prune_periodic(ckpt_dir: Path, keep: int = KEEP_PERIODIC):
    """Delete all but the newest `keep` periodic checkpoints (and their manifests).
    Only files matching PERIODIC_RE in ckpt_dir are considered."""
    ckpt_dir = Path(ckpt_dir)
    per = sorted(((int(m.group(1)), int(m.group(2)), p) for p in ckpt_dir.iterdir()
                  if (m := PERIODIC_RE.match(p.name))))
    removed = []
    for _, _, p in per[:-keep] if keep > 0 else per:
        for q in (p, p.with_suffix(".json")):
            if q.exists():
                q.unlink()
                removed.append(q.name)
    return removed


def rng_state(np_rng: np.random.Generator) -> dict:
    import random
    return {"torch": torch.get_rng_state(), "numpy_generator": np_rng.bit_generator.state,
            "numpy_global": np.random.get_state(), "python": random.getstate()}


def set_rng_state(state: dict, np_rng: np.random.Generator):
    import random
    torch.set_rng_state(state["torch"])
    np_rng.bit_generator.state = state["numpy_generator"]
    np.random.set_state(state["numpy_global"])
    random.setstate(state["python"])
