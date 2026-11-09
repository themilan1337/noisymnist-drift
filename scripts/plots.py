"""Read results/runs/*.json, write results/summary.csv and the two figures. Run after `final`."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from nmnist.core import IS_CENTER  # noqa: E402

RES = Path(__file__).resolve().parents[1] / "results"
COL = {"sgd": "#0072B2", "adam": "#E69F00", "idbd": "#009E73"}
NAME = {"sgd": "SGD (tuned)", "adam": "Adam (tuned)", "idbd": "per-weight meta-descent (ours)"}
runs = [json.loads(f.read_text()) for f in sorted((RES / "runs").glob("*.json"))]


def sel(opt, drift):
    return [r for r in runs if r["opt"] == opt and r["drift"] == drift]


def center_stats(r):
    frac, mean = np.array(r["maps"][0]).ravel(), np.array(r["maps"][1]).ravel()
    return (frac[IS_CENTER].mean(), frac[~IS_CENTER].mean(), mean[IS_CENTER].mean() / 5e-5,
            mean[~IS_CENTER].mean() / 5e-5)


rows = ["opt,drift,seeds,steps,hp,clean_mse_mean,clean_mse_sd,digit_mse,nodigit_mse,sign_acc_digit,"
        "center_over_thresh,outer_over_thresh,center_mean_abs_w_vs_init,outer_mean_abs_w_vs_init"]
for drift in (0.0, 1.0):
    for opt in COL:
        rs = [r for r in sel(opt, drift) if not r["diverged"]]
        if not rs:
            continue
        fin = [r["curve"][-1] for r in rs]
        cs = np.array([center_stats(r) for r in rs]).mean(0)
        g = lambda k: np.mean([f[k] for f in fin])  # noqa: E731
        rows.append(
            f"{opt},{drift:g},{len(rs)},{rs[0]['steps']},\"{json.dumps(rs[0]['hp'])}\","
            f"{g('mse_clean'):.4f},{np.std([f['mse_clean'] for f in fin]):.4f},"
            f"{g('mse_digit'):.4f},{g('mse_nodigit'):.5f},{g('sign_acc_digit'):.3f},"
            + ",".join(f"{c:.4f}" for c in cs))
(RES / "summary.csv").write_text("\n".join(rows) + "\n")

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
for ax, drift, title in zip(axs, (0.0, 1.0), ("stationary noise (the post's setup)", "drifting noise")):
    for opt in COL:
        rs = [r for r in sel(opt, drift) if not r["diverged"]]
        if not rs:
            continue
        x = [c["step"] for c in rs[0]["curve"]]
        y = np.array([[c["mse_clean"] for c in r["curve"]] for r in rs])
        ax.plot(x, y.mean(0), color=COL[opt], label=NAME[opt], lw=2)
        ax.fill_between(x, y.min(0), y.max(0), color=COL[opt], alpha=0.2)
    ax.axhline(0.1, color="gray", ls="--", lw=1)
    ax.text(x[0], 0.1015, "predict 0 for everything: 0.1", color="gray", fontsize=8)
    ax.set(title=title, xlabel="training samples (one pass)")
axs[0].set_ylabel("held-out MSE vs clean target")
axs[0].legend(fontsize=8, frameon=False)
fig.suptitle("NoisyMNIST rebuild, 256 hidden ReLU units, 3 seeds (band = min to max)", fontsize=10)
fig.tight_layout()
fig.savefig(RES / "fig_curves.png", dpi=150)

fig, axs = plt.subplots(2, 3, figsize=(9, 6.2))
for i, drift in enumerate((0.0, 1.0)):
    for j, opt in enumerate(COL):
        rs = [r for r in sel(opt, drift) if not r["diverged"] and r["seed"] == 0]
        ax = axs[i, j]
        ax.axis("off")
        if rs:
            im = ax.imshow(np.array(rs[0]["maps"][0]), cmap="viridis", vmin=0, vmax=1)
            ax.set_title(f"{NAME[opt]}\n{'drift' if drift else 'stationary'}, seed 0", fontsize=8)
fig.colorbar(im, ax=axs, shrink=0.6, label="share of hidden units with |input weight| > 0.0002")
fig.savefig(RES / "fig_weight_maps.png", dpi=150)
print((RES / "summary.csv").read_text())
