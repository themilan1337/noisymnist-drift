"""The post's linear problem (4096 Bernoulli(0.01) features, one predictable, target noise var 5).
SGD at three step sizes vs meta-normalised IDBD, 200k samples, 3 seeds -> results/linear_demo.csv"""
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from nmnist.linear import run, summary

CONF = [("sgd", dict(lr=0.001)), ("sgd", dict(lr=0.003)), ("sgd", dict(lr=0.01)),
        ("idbd", dict(alpha0=0.01, theta=0.3))]


def f(a):
    (algo, kw), seed = a
    return algo, kw, seed, summary(run(algo, steps=200_000, seed=seed, **kw))


if __name__ == "__main__":
    with Pool(4) as p:
        out = p.map(f, [(c, s) for c in CONF for s in (0, 1, 2)])
    rows = ["algo,hp,seeds,clean_mse,w_signal,mean_abs_w_noise,max_abs_w_noise,mean_alpha_noise"]
    for algo, kw in CONF:
        rs = [o[3] for o in out if o[0] == algo and o[1] == kw]
        m = lambda k: np.mean([r[k] for r in rs])  # noqa: E731
        rows.append(f"{algo},\"{kw}\",{len(rs)},{m('clean_mse'):.4f},{m('w_signal'):.3f},"
                    f"{m('mean_abs_w_noise'):.4f},{m('max_abs_w_noise'):.3f},{m('mean_alpha_noise'):.5f}")
    path = Path(__file__).resolve().parents[1] / "results" / "linear_demo.csv"
    path.write_text("\n".join(rows) + "\n")
    print(path.read_text())
