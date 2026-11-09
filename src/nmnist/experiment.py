"""Tune on a separate seed, then run the chosen settings on fresh seeds.

  uv run python -m nmnist.experiment tune  [--steps 20000]
  uv run python -m nmnist.experiment final [--steps 60000]
  uv run python -m nmnist.experiment smoke
Every run writes results/ files; nothing here is reported unless the file exists.
"""
import argparse
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from nmnist.core import train, weight_map
from nmnist.data import load_mnist, sha256

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
HIDDEN = 256
TUNE_SEED, FINAL_SEEDS = 100, (0, 1, 2)
GRID = {
    "sgd": [dict(lr=v) for v in (0.003, 0.01, 0.02, 0.03, 0.05)],
    "adam": [dict(lr=v) for v in (1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3)],
    "idbd": [dict(alpha0=a, theta=t) for a, t in itertools.product((0.003, 0.01, 0.03),
                                                                   (0.003, 0.01, 0.03, 0.1))],
}
DATA = None


def _data():
    global DATA
    if DATA is None:
        DATA = load_mnist()
    return DATA


def run(job):
    name, hp, drift, seed, steps, hidden = job
    d = _data()
    t0 = time.time()
    net, opt, curve = train(name, hp, hidden, steps, seed, drift, d[0], d[1], d[2], d[3])
    fin = curve[-1] if curve else {}
    ok = bool(curve) and len(curve) == 10 and np.isfinite(fin["mse_clean"])
    return {"opt": name, "hp": hp, "drift": drift, "seed": seed, "steps": steps, "hidden": hidden,
            "diverged": not ok, "seconds": round(time.time() - t0, 1), "curve": curve,
            "maps": [m.tolist() for m in weight_map(net)] if ok else None}


def score(r):
    return np.mean([c["mse_clean"] for c in r["curve"][-2:]]) if not r["diverged"] else np.inf


def pool_map(jobs, procs=8):
    with Pool(procs) as p:
        return list(p.imap(run, jobs))


def tune(steps, procs, only=None):
    """Runs the grid (or only the optimisers in `only`, keeping earlier rows of the others)."""
    jobs = [(n, hp, dr, TUNE_SEED, steps, HIDDEN) for dr in (0.0, 1.0) for n, g in GRID.items()
            if only is None or n in only for hp in g]
    rows = {}
    if (RES / "tuning.csv").exists():
        for line in (RES / "tuning.csv").read_text().splitlines()[1:]:
            opt, drift, rest = line.split(",", 2)
            hp, score_ = rest.rsplit(",", 1)
            rows[(opt, float(drift), hp)] = float(score_)
    for r in pool_map(jobs, procs):
        rows[(r["opt"], r["drift"], '"' + json.dumps(r["hp"]) + '"')] = score(r)
    RES.mkdir(exist_ok=True)
    (RES / "tuning.csv").write_text("opt,drift,hp,score_clean_mse\n" + "\n".join(
        f"{o},{d:g},{hp},{sc:.5f}" for (o, d, hp), sc in sorted(rows.items())) + "\n")
    best = {}
    for (o, d, hp), sc in rows.items():
        k = f"{o}_drift{d:g}"
        if k not in best or sc < best[k][1]:
            best[k] = (json.loads(hp.strip('"').replace('""', '"')), sc)
    (RES / "best.json").write_text(json.dumps(
        {k: {"hp": hp, "score": sc, "tune_seed": TUNE_SEED, "tune_steps": steps}
         for k, (hp, sc) in best.items()}, indent=1))
    print({k: (hp, round(sc, 4)) for k, (hp, sc) in best.items()})


def final(steps, procs):
    best = json.loads((RES / "best.json").read_text())
    jobs = [(k.split("_")[0], b["hp"], float(k.split("drift")[1]), s, steps, HIDDEN)
            for k, b in best.items() for s in FINAL_SEEDS]
    out = pool_map(jobs, procs)
    (RES / "runs").mkdir(exist_ok=True)
    for r in out:
        (RES / "runs" / f"{r['opt']}_drift{r['drift']:g}_seed{r['seed']}.json").write_text(
            json.dumps(r))
    (RES / "data_sha256.txt").write_text(f"mnist.npz sha256 {sha256()}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "final", "smoke"])
    ap.add_argument("--steps", type=int)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--only", nargs="*", help="tune only these optimisers, keep other rows")
    a = ap.parse_args()
    if a.mode == "smoke":
        for n, g in GRID.items():
            r = run((n, g[0], 1.0, 0, 1000, 64))
            print(n, r["seconds"], r["curve"][-1])
    elif a.mode == "tune":
        tune(a.steps or 20_000, a.procs, a.only)
    else:
        final(a.steps or 60_000, a.procs)
