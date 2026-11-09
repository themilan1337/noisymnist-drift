import numpy as np

from nmnist import core
from nmnist.core import IS_CENTER, Adam, Net, SGD, Stream, meta_update
from nmnist.linear import run, summary

IMG = np.random.default_rng(0).integers(0, 256, (50, 28, 28)).astype(np.uint8)
LAB = np.arange(50) % 10


def test_stream_matches_post_setup():
    st = Stream(IMG, LAB, 1)
    n, digits, noise, ys, cleans = 20_000, 0, 0.0, [], []
    for _ in range(n):
        idx, val, y, clean = st.step()
        digits += clean != 0
        noise += (~IS_CENTER[idx]).sum()
        ys.append(y - clean)
        cleans.append(clean)
    assert abs(digits / n - 0.1) < 0.01
    assert abs(noise / n / (core.N_IN - 784) - 0.01) < 0.0005
    assert abs(np.var(ys) - 5.0) < 0.25 and abs(np.mean(ys)) < 0.05
    assert set(cleans) == {-1.0, 0.0, 1.0}


def test_drift_moves_rates_and_stays_near_base():
    st = Stream(IMG, LAB, 2, drift=1.0, tau=200.0)
    p0 = st.p.copy()
    ps = []
    for _ in range(4000):
        st.step()
        ps.append(st.p.copy())
    ps = np.array(ps)
    assert np.abs(np.log(ps[-1] / p0)).mean() > 0.3  # it drifted
    assert 0.5 < np.std(core.logit(ps[::50]), axis=0).mean() / 1.0 < 1.5  # OU std ~ sig_logit
    assert np.allclose(Stream(IMG, LAB, 2, drift=0.0).p, 0.01)  # stationary stays exactly at 0.01


def test_gradient_matches_finite_difference():
    net = Net(8, 0)
    net.w2[:] = np.random.default_rng(1).normal(0, 1, 8)
    net.W1[:] = np.random.default_rng(2).normal(0, 1, net.W1.shape)
    idx, val, target = np.array([3, 70, 900]), np.array([1.0, 0.5, 1.0], np.float32), 0.7
    z, h, yhat = net.forward(idx, val)
    g1, g2, j1, j2 = net.grads(idx, val, z, h, target - yhat)
    loss = lambda: 0.5 * (target - net.forward(idx, val)[2]) ** 2  # noqa: E731
    for arr, i, g in [(net.W1, (70, 2), g1[1, 2]), (net.w2, 5, g2[5])]:
        old = arr[i]
        arr[i] = old + 1e-3
        up = loss()
        arr[i] = old - 1e-3
        dn = loss()
        arr[i] = old
        assert abs(-(up - dn) / 2e-3 - g) < 2e-2 * max(1, abs(g))  # ascent direction = -dL/dw
    assert np.allclose(j1, (val[:, None] * (net.w2 * (z > 0))[None, :]) ** 2)


def test_sgd_step_is_lr_times_gradient():
    net = Net(4, 0)
    net.w2[:] = 1.0
    before = net.W1.copy()
    idx, val = np.array([5]), np.array([1.0], np.float32)
    z, h, _ = net.forward(idx, val)
    SGD(net, 0.1).step(idx, val, z, h, 2.0)
    mask = (z > 0)
    assert np.allclose(net.W1[5] - before[5], 0.1 * 2.0 * mask)
    assert np.allclose(np.delete(net.W1, 5, 0), np.delete(before, 5, 0))


def test_adam_matches_textbook_formula():
    net = Net(3, 0)
    net.w2[:] = [1.0, -1.0, 0.5]
    ref_w = net.W1.astype(np.float64).copy()
    opt = Adam(net, lr=0.01)
    m, v = np.zeros_like(ref_w), np.zeros_like(ref_w)
    rng = np.random.default_rng(3)
    for t in range(1, 6):
        idx, val = np.array([1, 2]), rng.uniform(0.5, 1, 2).astype(np.float32)
        z, h, yhat = net.forward(idx, val)
        delta = 1.0 - yhat
        g1 = np.zeros_like(ref_w)
        g1[idx] = -net.grads(idx, val, z, h, delta)[0]
        opt.step(idx, val, z, h, delta)
        m = 0.9 * m + 0.1 * g1
        v = 0.999 * v + 0.001 * g1**2
        ref_w -= 0.01 * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-8)
    assert np.abs(net.W1 - ref_w).max() < 2e-6


def test_meta_update_raises_alpha_for_consistent_gradient_and_lowers_it_for_flipping():
    beta, h, nu = np.full(2, np.log(0.01)), np.zeros(2), np.zeros(2)
    for t in range(200):
        g = np.array([0.5, 0.5 * (-1) ** t])  # weight 0 always pushed one way, weight 1 flips
        a = meta_update(beta, h, nu, g, np.ones(2), 0.05, 100.0)
        h[:] = h * np.maximum(0, 1 - a) + a * g
    assert a[0] > 0.01 > a[1]


def test_idbd_shrinks_step_size_of_noise_features_in_the_linear_problem():
    r = run("idbd", n_features=256, p=0.01, steps=100_000, alpha0=0.01, theta=0.3, seed=1)
    s = summary(r, p=0.01)
    assert s["mean_alpha_noise"] < 0.3 * 0.01  # noise features' step sizes fall well below start
    assert 0.7 < s["w_signal"] < 1.4
