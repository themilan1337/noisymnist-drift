"""NoisyMNIST stream (stationary or drifting noise), a 2-layer ReLU net, and three online learners.

Setup follows the public Oak Lab post (oaklab.ai, 13 July 2026): 64x64 input, MNIST digit in the
centre 28x28 on 10% of samples, Bernoulli(0.01) noise on every other pixel, target +1 odd / -1 even /
0 with no digit, Gaussian target noise with variance 5, ReLU hidden layer, input weights uniform in
(-1e-4, 1e-4), output weights zero. The post gives no learning rates, sample counts or optimizer
details, and no NetworkIDBD equations. MetaIDBD below is OUR candidate, not their algorithm.
Drift is our addition (see README): per-pixel noise rate and target-noise variance follow
mean-reverting random walks (OU) in log-odds / log space.
"""
import numpy as np

SIDE, N_IN = 64, 64 * 64
LO = (SIDE - 28) // 2
CENTER = (np.arange(LO, LO + 28)[:, None] * SIDE + np.arange(LO, LO + 28)[None, :]).ravel()
IS_CENTER = np.zeros(N_IN, bool)
IS_CENTER[CENTER] = True
BASE_P, BASE_VAR, P_DIGIT = 0.01, 5.0, 0.1
THRESH = 2e-4  # the post's drawing threshold: slightly above the largest initial weight


def logit(p):
    return np.log(p / (1 - p))


class Stream:
    """Online stream. drift=0 is the post's stationary setup; drift=1 adds the OU drift below."""

    def __init__(self, images, labels, seed, drift=0.0, tau=5000.0, sig_logit=1.0, sig_logvar=0.5):
        self.img, self.lab = images, labels
        self.rng = np.random.default_rng(seed)
        self.drift, self.tau = drift, tau
        self.sig_logit, self.sig_logvar = sig_logit * drift, sig_logvar * drift
        self.z = self.rng.normal(0, self.sig_logit, N_IN)  # stationary start
        self.s = self.rng.normal(0, self.sig_logvar)

    @property
    def p(self):
        return 1 / (1 + np.exp(-(logit(BASE_P) + self.z)))

    @property
    def var(self):
        return BASE_VAR * np.exp(self.s)

    def _drift(self):
        if self.drift:
            k = np.sqrt(2 / self.tau)
            self.z += -self.z / self.tau + self.sig_logit * k * self.rng.standard_normal(N_IN)
            self.s += -self.s / self.tau + self.sig_logvar * k * self.rng.standard_normal()

    def sample(self, p=None):
        """-> (active indices, values, clean target, has_digit)."""
        p = self.p if p is None else p
        noisy = np.flatnonzero((self.rng.random(N_IN) < p) & ~IS_CENTER)
        idx, val, clean, has = noisy, np.ones(len(noisy), np.float32), 0.0, False
        if self.rng.random() < P_DIGIT:
            k = self.rng.integers(len(self.img))
            px = self.img[k].ravel()
            nz = np.flatnonzero(px)
            idx = np.concatenate([noisy, CENTER[nz]])
            val = np.concatenate([val, px[nz].astype(np.float32) / 255])
            clean, has = (1.0 if self.lab[k] % 2 else -1.0), True
        return idx, val, clean, has

    def step(self):
        """One training sample: (idx, val, noisy target, clean target)."""
        idx, val, clean, _ = self.sample()
        y = clean + self.rng.normal(0, np.sqrt(self.var))
        self._drift()
        return idx, val, y, clean

    def eval_set(self, n):
        """n held-out samples at the CURRENT noise state, clean targets, as a dense matrix."""
        X, y, has = np.zeros((n, N_IN), np.float32), np.zeros(n), np.zeros(n, bool)
        p = self.p
        for i in range(n):
            idx, val, y[i], has[i] = self.sample(p)
            X[i, idx] = val
        return X, y, has


class Net:
    def __init__(self, hidden, seed):
        rng = np.random.default_rng(seed + 10_000)
        self.W1 = rng.uniform(-1e-4, 1e-4, (N_IN, hidden)).astype(np.float32)
        self.w2 = np.zeros(hidden, np.float32)

    def forward(self, idx, val):
        z = val @ self.W1[idx]
        h = np.maximum(z, 0)
        return z, h, float(h @ self.w2)

    def predict(self, X):
        return np.maximum(X @ self.W1, 0) @ self.w2

    def grads(self, idx, val, z, h, delta):
        """Ascent direction delta * dy/dw (sparse rows of W1) and its squared Jacobian (GGN diag)."""
        a = (self.w2 * (z > 0)).astype(np.float32)
        j1 = val[:, None] * a[None, :]
        return delta * j1, delta * h, j1 * j1, h * h


class SGD:
    def __init__(self, net, lr):
        self.net, self.lr = net, lr

    def step(self, idx, val, z, h, delta):
        g1, g2, _, _ = self.net.grads(idx, val, z, h, delta)
        self.net.W1[idx] += self.lr * g1
        self.net.w2 += self.lr * g2


class Adam:
    """Standard dense online Adam (batch of one), moments decay on every weight every step."""

    def __init__(self, net, lr, b1=0.9, b2=0.999, eps=1e-8):
        self.net, self.lr, self.b1, self.b2, self.eps, self.t = net, lr, b1, b2, eps, 0
        self.m1, self.v1 = np.zeros_like(net.W1), np.zeros_like(net.W1)
        self.m2, self.v2 = np.zeros_like(net.w2), np.zeros_like(net.w2)
        self.full, self.tmp = np.zeros_like(net.W1), np.zeros_like(net.W1)

    def _upd(self, w, m, v, g, tmp):
        m *= self.b1
        m += (1 - self.b1) * g
        np.multiply(g, g, out=tmp)
        tmp *= 1 - self.b2
        v *= self.b2
        v += tmp
        c1, c2 = 1 - self.b1**self.t, 1 - self.b2**self.t
        np.divide(v, c2, out=tmp)
        np.sqrt(tmp, out=tmp)
        tmp += self.eps
        np.divide(m, tmp, out=tmp)
        tmp *= self.lr / c1
        w -= tmp

    def step(self, idx, val, z, h, delta):
        g1, g2, _, _ = self.net.grads(idx, val, z, h, delta)
        self.t += 1
        self.full[:] = 0
        self.full[idx] = -g1  # gradient of the loss = minus the ascent direction
        self._upd(self.net.W1, self.m1, self.v1, self.full, self.tmp)
        self._upd(self.net.w2, self.m2, self.v2, -g2, np.empty_like(g2))


def meta_update(beta, h, nu, g, j2, theta, tau):
    """One meta-normalised IDBD step on arrays of matching shape (Autostep-style, Mahmood et al.
    2012; Mahmood MSc 2010). Returns the new step sizes alpha and the weight change alpha*g.
    beta, h, nu are updated in place. Effective-step normalisation is done by the caller."""
    gh = g * h
    nu[:] = np.maximum(np.abs(gh), nu + (1 / tau) * np.exp(beta) * j2 * (np.abs(gh) - nu))
    beta += theta * np.where(nu > 0, gh / np.where(nu > 0, nu, 1), 0)
    return np.exp(beta)


class MetaIDBD:
    """Per-weight step sizes alpha = exp(beta) learned by meta-descent on the squared error, for both
    layers, using the diagonal Gauss-Newton term in place of x^2 (nonlinear extension). Sparse: only
    weights whose input is active this step change (ponytail: the step-size rescaling M below is
    applied to active weights only, not to all weights as in the original Autostep)."""

    def __init__(self, net, alpha0, theta, tau=10_000.0):
        self.net, self.theta, self.tau = net, theta, tau
        b = np.log(alpha0)
        self.b1, self.h1, self.n1 = (np.full_like(net.W1, b), np.zeros_like(net.W1),
                                     np.zeros_like(net.W1))
        self.b2, self.h2, self.n2 = (np.full_like(net.w2, b), np.zeros_like(net.w2),
                                     np.zeros_like(net.w2))

    def step(self, idx, val, z, h, delta):
        net = self.net
        g1, g2, j1, j2 = net.grads(idx, val, z, h, delta)
        b1, h1, n1 = self.b1[idx], self.h1[idx], self.n1[idx]
        a1 = meta_update(b1, h1, n1, g1, j1, self.theta, self.tau)
        a2 = meta_update(self.b2, self.h2, self.n2, g2, j2, self.theta, self.tau)
        m = max(float((a1 * j1).sum() + (a2 * j2).sum()), 1.0)  # effective step, as in Autostep
        if m > 1.0:
            a1, a2 = a1 / m, a2 / m
            b1 -= np.log(m)
            self.b2 -= np.log(m)
        net.W1[idx] += a1 * g1
        net.w2 += a2 * g2
        self.h1[idx] = h1 * np.maximum(0, 1 - a1 * j1) + a1 * g1
        self.h2 = self.h2 * np.maximum(0, 1 - a2 * j2) + a2 * g2
        self.b1[idx], self.n1[idx] = b1, n1


def evaluate(net, stream, n=2000):
    X, y, has = stream.eval_set(n)
    e = net.predict(X) - y
    return {
        "mse_clean": float(np.mean(e**2)),
        "mse_digit": float(np.mean(e[has] ** 2)),
        "mse_nodigit": float(np.mean(e[~has] ** 2)),
        "sign_acc_digit": float(np.mean(np.sign(net.predict(X)[has]) == np.sign(y[has]))),
    }


def weight_map(net):
    """Per input pixel: share of hidden units whose input weight exceeds the post's threshold, and
    the mean |w| (init mean is 5e-5)."""
    a = np.abs(net.W1)
    return (a > THRESH).mean(1).reshape(SIDE, SIDE), a.mean(1).reshape(SIDE, SIDE)


def make_opt(name, net, **hp):
    return {"sgd": SGD, "adam": Adam, "idbd": MetaIDBD}[name](net, **hp)


def train(opt_name, hp, hidden, steps, seed, drift, images, labels, ev_images, ev_labels,
          evals=10, n_eval=2000):
    st = Stream(images, labels, seed, drift)
    ev = Stream(ev_images, ev_labels, seed + 50_000, drift)
    net = Net(hidden, seed)
    opt = make_opt(opt_name, net, **hp)
    curve, every = [], steps // evals
    np.seterr(all="ignore")  # a diverged run is recorded as such below, not as a warning flood
    for t in range(1, steps + 1):
        idx, val, y, _ = st.step()
        z, h, yhat = net.forward(idx, val)
        opt.step(idx, val, z, h, y - yhat)
        if t % every == 0:
            ev.z, ev.s = st.z.copy(), st.s  # evaluate in the training stream's current noise state
            curve.append({"step": t, **evaluate(net, ev, n_eval)})
            if not np.isfinite(net.w2).all():
                break
    return net, opt, curve
