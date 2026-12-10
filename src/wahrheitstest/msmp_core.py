"""The core of msmp, the R framework we use for client MMMs, as ported to Python (msmp-py).

Only the parts the test needs, copied unchanged from the port (which is checked number for number against R):

* ``adstockv2``: geometric carry-over, y_t = x_t + (1 - decay) * y_{t-1}.
* ``adstockv3``: every positive impulse decays geometrically, is cut after ``length`` periods and rescaled so that
  its contribution over the *remaining* series equals the impulse. Near the end of the data that inflates the
  carry-over (constant spend 100, decay 0.3: the last week reads 204).
* ``adstockv3f``: the fix (msmp-py since December 2026): every impulse is normalised by its full profile instead.
* ``*_log``: log(x * Scale + 1) after the adstock, for diminishing returns.
* ``bayes_regression`` (R: ``my_bayes``): normal priors on every coefficient, conjugate posterior in closed form.
  Step 1 estimates the noise variance with diffuse priors, step 2 applies the given priors. In the client models
  every prior is Prior_Mean 0, Prior_SD 1e12, so the posterior mean is the least-squares fit.
* ``aliased``: the columns R's ``lm`` would report as NA (rank deficient). ``my_bayes`` itself would crash on them;
  the caller drops them first and reports them as not estimable.
"""

from __future__ import annotations

import numpy as np

PRIOR_SD = 1e12      # what every variable in the Bank Cler model uses


def adstockv2(x: np.ndarray, decay: float) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    acc = 0.0
    for t, v in enumerate(x):
        acc = v if t == 0 else acc * (1 - decay) + v
        out[t] = acc
    return out


def adstockv3(x: np.ndarray, decay: float, peak: int = 1, length: int = 600) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = len(x)
    out = np.zeros(n)
    keep = 1 - decay
    for i in range(n):
        value = x[i]
        if not value > 0:
            continue
        res = np.zeros(n)
        start = i + peak - 1
        if start < n:
            res[start:] = value * keep ** np.arange(n - start)
        for j in range(1, peak):
            if i + j - 1 < n:
                res[i + j - 1] = j / peak * value
        if n >= i + 1 + length:
            res[i + length:] = 0.0
        s = res.sum()
        if s != 0:
            res = res * value / s
        out += res
    return out


def adstockv3f(x: np.ndarray, decay: float, peak: int = 1, length: int = 600) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    n = len(x)
    prof = np.zeros(length)
    prof[peak - 1:] = (1 - decay) ** np.arange(length - peak + 1)
    for j in range(1, peak):
        prof[j - 1] = j / peak
    prof /= prof.sum()
    out = np.zeros(n)
    for i in np.flatnonzero(x > 0):
        m = min(length, n - i)
        out[i:i + m] += x[i] * prof[:m]
    return out


def adstockv3_log(x: np.ndarray, decay: float, scale: float) -> np.ndarray:
    return np.log(adstockv3(x, decay) * scale + 1)


def adstockv3f_log(x: np.ndarray, decay: float, scale: float) -> np.ndarray:
    return np.log(adstockv3f(x, decay) * scale + 1)


def adstockv2_log(x: np.ndarray, decay: float, scale: float) -> np.ndarray:
    """As msmp light uses it: Scale = scale * decay brings the steady state back to the weekly spend."""
    return np.log(adstockv2(x, decay) * scale * decay + 1)


TRANSFORMS = {"adstockv3_log": adstockv3_log, "adstockv3f_log": adstockv3f_log, "adstockv2_log": adstockv2_log}


def aliased(X: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    """Columns that are (numerically) a combination of the ones before them, by R's dqrdc2 rule (msmp-py)."""
    Q = np.zeros((X.shape[0], 0))
    out = np.zeros(X.shape[1], dtype=bool)
    for j in range(X.shape[1]):
        col = X[:, j].astype(float)
        norm0 = np.linalg.norm(col)
        r = col - Q @ (Q.T @ col) if Q.shape[1] else col
        r = r - Q @ (Q.T @ r) if Q.shape[1] else r
        nr = np.linalg.norm(r)
        if norm0 == 0 or nr < tol * norm0:
            out[j] = True
        else:
            Q = np.column_stack([Q, r / nr])
    return out


def bayes_regression(X: np.ndarray, y: np.ndarray, prior_mean: np.ndarray, prior_sd: np.ndarray):
    """Returns posterior mean, posterior sd and the in-sample R²."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, k = X.shape
    big = 10000.0

    def solve(betabar, sig2, sd2):
        A = sig2 * np.diag(1 / sd2)
        U = np.diag(np.sqrt(np.diag(A)))
        W = np.vstack([X, U])
        nu = np.concatenate([y, U @ betabar])
        return np.linalg.solve(W.T @ W, W.T @ nu), A

    b0, _ = solve(np.zeros(k), 1.0, np.full(k, big))
    sig2_hat = float(np.sum((X @ b0 - y) ** 2) / (n - k))
    b, A = solve(np.asarray(prior_mean, dtype=float), sig2_hat, np.asarray(prior_sd, dtype=float) ** 2)
    var_cov = sig2_hat * np.linalg.inv(X.T @ X + A)
    resid = y - X @ b
    r2 = 1 - float(resid @ resid) / float(np.sum((y - y.mean()) ** 2))
    return b, np.sqrt(np.diag(var_cov)), r2
