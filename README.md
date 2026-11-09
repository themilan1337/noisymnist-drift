# NoisyMNIST with drifting noise, small CPU rebuild

## What this is

Prof. Sutton's Oak Lab post (13 July 2026, "Learning from experience instead of curated datasets", https://oaklab.ai/posts/learning-from-experience-instead-of-curated-datasets.html) shows NoisyMNIST: a 64x64 input where an MNIST digit sits in the centre 28x28 on 10% of samples and every other pixel is Bernoulli(0.01) noise. The post's evidence is qualitative: weight pictures (Figures 7 and 8) saying SGD grows weights from all inputs while NetworkIDBD grows only the centre ones. It gives no learning rates, sample counts, code or NetworkIDBD equations.

This folder rebuilds that setup on a CPU, adds drift, adds an honest tuned Adam baseline, and reports what happened, including where it does not reproduce the post.

## What was run (all outputs are in `results/`)

- Stream: the post's stated parameters (sources and what is ours are in `SOURCES.md` and the top of `src/nmnist/core.py`). Hidden layer 256 ReLU units, not the post's 10,000, to fit a laptop.
- Drift (our addition, not the post's): every pixel's noise rate follows a mean-reverting random walk in log-odds (stationary spread 1.0, time constant 5,000 samples), and the target-noise variance follows one in log space (spread 0.5). Held-out data is drawn at the training stream's current noise state.
- Three learners, one pass of 60,000 samples, batch of one:
  - SGD, step size tuned.
  - Adam, step size tuned (dense, standard moments).
  - "Per-weight meta-descent (ours)": a per-weight step size learned by an IDBD-style meta-gradient with Autostep-style normalisation, with a diagonal Gauss-Newton term standing in for x squared. This is OUR guess at how to extend IDBD to a network. It is not NetworkIDBD (not published). The method of the paper "Meta-descent normalization in continual learning" is not implemented here; it may be close, and implementing it is the next step.
- Tuning: grids in `src/nmnist/experiment.py`, scored on one separate seed (100) at 20,000 samples, for stationary and drifting streams separately: `results/tuning.csv`, `results/best.json`. Final runs on fresh seeds 0, 1, 2 at 60,000 samples: `results/runs/*.json`, summarised in `results/summary.csv`.
- Linear problem of the post's Figures 1 to 5 (4,096 features, one predictable, 200,000 samples): `results/linear_demo.csv`.
- Held-out MSE is against the clean target on 2,000 fresh samples; predicting 0 everywhere scores about 0.1 (digits are 10% of samples with target +1 or -1).

## Result

Chart: `results/fig_curves.png` (held-out MSE against samples, both streams). Weight maps: `results/fig_weight_maps.png`.

Held-out clean-target MSE after 60,000 samples, mean of 3 seeds (sd over the 3 seeds, population form, in brackets), from `results/summary.csv`:

| Stream | SGD | Adam | per-weight meta-descent (ours) |
|---|---|---|---|
| stationary | 0.090 (0.030) | 0.065 (0.018) | 0.101 (0.057) |
| drifting | 0.127 (0.055) | 0.050 (0.007) | 0.075 (0.015) |

Robustness check on the mean of the last 3 evaluations instead of the last point (`results/last3_check.txt`): drifting 0.098 SGD, 0.052 Adam, 0.076 meta-descent; stationary 0.118, 0.055, 0.080. The order Adam, then meta-descent, then SGD holds there in both streams.

What to take from it, and what not:
1. Tuned Adam is the best learner here in both streams, and the least noisy across seeds. Our meta-descent candidate did not beat it.
2. Under drift our meta-descent beat tuned SGD in this run (0.075 against 0.127, but SGD's spread is large: seeds 0 and 2 end at 0.198 and 0.117 on the last point). With 3 seeds that is a hint, not a result. On the stationary stream the three are not separable at the last point.
3. Weight maps do not reproduce Figure 8 of the post. Share of hidden units with |input weight| above the post's 0.0002 threshold, centre 28x28 against the rest (`summary.csv`, mean of 3 seeds): SGD stationary 0.42 vs 0.70, Adam 0.71 vs 0.99, meta-descent 0.39 vs 0.55. The centre is never the high region. SGD does show the spread-over-all-inputs picture of Figure 7. Our meta-descent does not give the post's centre-only picture. So our candidate is not NetworkIDBD, or the setting is too small, or the metric differs; we do not know which.
4. Linear problem (`linear_demo.csv`): our meta-descent at one setting (0.4071) was worse than SGD at its smallest step size (0.1038), so we do not show it shrinking the noise weights better than a small-step SGD there. The step size on the noise weights did fall to 0.0014 from 0.01 and the signal weight is near 1 (0.91), so the mechanism acts but is not enough at this setting.
5. All of this is one hidden size, one pass, 3 seeds, MNIST from the Keras mirror (sha256 in `results/data_sha256.txt`).

## Limits

- The post's 10,000 hidden units and its sample counts were not used.
- The drift is our design; the paper "Meta-descent normalization in continual learning" is not implemented, and it may define tracking tasks differently.
- Tuning used one seed and 20,000 samples; final runs are 60,000 samples. A setting good at 20,000 may not be best at 60,000.
- The weight-map threshold is the post's, applied to a smaller network.
- Evaluation noise is large (2,000 held-out samples, about 200 with a digit), visible as the spikes in the curves.

## How to run

```
uv sync
uv run pytest                                   # 7 tests, seconds
uv run python -m nmnist.experiment tune         # grids on seed 100
uv run python -m nmnist.experiment final        # 18 runs; about 30 min on a 10-core laptop (Adam about 30 min per run, SGD about 1 min)
uv run python scripts/plots.py                  # summary.csv and both figures
uv run python scripts/linear_demo.py            # linear_demo.csv
```
Python 3.12, numpy 2.3.4, matplotlib 3.10.7 pinned in `pyproject.toml` and `uv.lock`. MNIST downloads to `data/raw/` (git-ignored).

## Files

`SOURCES.md` (what each source was used for and how it was checked), `src/` (stream, learners), `scripts/` (plots, linear demo), `tests/`, `results/` (all run outputs).

## Next

- Read the paper "Meta-descent normalization in continual learning" and implement its method as a fourth learner (no public copy found, see `SOURCES.md`).
- Scale to 10,000 hidden units (hours of CPU, Adam is the cost).
- More seeds, so the SGD against meta-descent comparison under drift can be called.
- The weight-map viewer proposed earlier is not built; the static weight maps are a placeholder for it.

## Where the headline numbers come from

- 0.050, 0.075, 0.127 (drifting stream, Adam, meta-descent, SGD): `results/summary.csv`, column `clean_mse_mean`, rows with drift 1.
- "Adam also led with no drift": same file, drift 0 rows (0.0653 against 0.0901 and 0.1007).
- 256 hidden units, 60,000 samples, 3 seeds: `HIDDEN` and the `final` default in `src/nmnist/experiment.py`; `results/runs/` has 18 files.
- "Centre-only weights of Figure 8": the post's own wording (checked on the page 2026-11-09); our maps are `results/fig_weight_maps.png` and the `center_over_thresh` and `outer_over_thresh` columns.
