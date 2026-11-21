"""Compare the printed log lines of the restarted runs (A, B) with the historical interrupted
runs. The interrupted logs are read only; nothing is reconstructed from them.

    PYTHONPATH=src .venv/bin/python scripts/compare_interrupted_logs.py
Writes results/validation/inverse/interrupted_log_match.json.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = {"m3A_t1_center": "inv_t1_center", "m3B_t1_random_s0": "inv_t1_random_s0"}
LINE = re.compile(r"stage (\d) it\s+(\d+) data (\S+) ode ((?:\S+ ){5}\S+)(?: \| (.*))?")


def parse(path):
    out = {}
    for line in path.read_text().splitlines():
        m = LINE.search(line)
        if m:
            params = dict(kv.split("=") for kv in (m.group(5) or "").split())
            out[(int(m.group(1)), int(m.group(2)))] = {"data": m.group(3), "ode": m.group(4),
                                                       "params": params}
    return out


def main():
    res = {}
    for new, old in PAIRS.items():
        a, b = parse(ROOT / "results" / old / "train.log"), parse(ROOT / "results" / new / "train.log")
        common = sorted(set(a) & set(b))
        mism = []
        for k in common:
            pa, pb = a[k], b[k]
            # old logs printed the first six parameters only
            same_p = all(pb["params"].get(n) == v for n, v in pa["params"].items())
            if pa["data"] != pb["data"] or pa["ode"] != pb["ode"] or not same_p:
                mism.append({"stage_it": k, "old": pa, "new": pb})
        res[new] = {"interrupted_run": old, "old_lines": len(a), "new_lines": len(b),
                    "compared": len(common), "last_compared": common[-1] if common else None,
                    "identical_printed_values": len(mism) == 0, "mismatches": mism[:5]}
    out = ROOT / "results" / "validation" / "inverse"
    out.mkdir(parents=True, exist_ok=True)
    (out / "interrupted_log_match.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: {kk: v[kk] for kk in ("compared", "last_compared", "identical_printed_values")}
                      for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
