"""The post's linear problem (Figures 1-5): feature 0 equals the target, the other features are
Bernoulli noise, target noise has variance 5. SGD vs meta-normalised IDBD (same update as the net)."""
import numpy as np

from nmnist.core import meta_update


def run(algo, n_features=4096, p=0.01, var=5.0, steps=50_000, lr=0.01, alpha0=0.01, theta=0.01,
        tau=10_000.0, seed=0):
    rng = np.random.default_rng(seed)
    w = np.zeros(n_features)
    beta, hh, nu = np.full(n_features, np.log(alpha0)), np.zeros(n_features), np.zeros(n_features)
    sq = np.zeros(n_features)  # running sum of squared weight change per feature
    for _ in range(steps):
        a = np.flatnonzero(rng.random(n_features) < p)
        y = float(0 in a) + rng.normal(0, np.sqrt(var))
        delta = y - w[a].sum()
        if algo == "sgd":
            step = lr * delta * np.ones(len(a))
        else:
            g, j2 = delta * np.ones(len(a)), np.ones(len(a))
            b, h_, n_ = beta[a], hh[a], nu[a]
            al = meta_update(b, h_, n_, g, j2, theta, tau)
            m = max(float(al.sum()), 1.0)
            if m > 1:
                al, b = al / m, b - np.log(m)
            step = al * g
            hh[a] = h_ * np.maximum(0, 1 - al) + al * g
            beta[a], nu[a] = b, n_
        w[a] += step
        sq[a] += step**2
    return {"w": w, "alpha": np.exp(beta), "sq_change": sq}


def summary(r, p=0.01):
    noise = np.abs(r["w"][1:])
    clean = float(p * ((r["w"][0] - 1) ** 2 + (r["w"][1:] ** 2).sum()))  # expected sq. error vs signal
    return {"clean_mse": clean, "w_signal": float(r["w"][0]), "mean_abs_w_noise": float(noise.mean()),
            "max_abs_w_noise": float(noise.max()),
            "mean_alpha_noise": float(r["alpha"][1:].mean()), "alpha_signal": float(r["alpha"][0])}
