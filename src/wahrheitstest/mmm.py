"""A small, transparent Marketing Mix Model.

    KPI_t = intercept + controls_t + sum_k beta_k * log(1 + scale_k * decay_k * adstock_k(spend_k)_t) + error

* adstock: classic geometric carry-over, a_t = x_t + (1 - decay) * a_{t-1}. Multiplying by ``decay`` brings the
  steady state back to the level of the weekly spend, so ``scale`` means the same for every decay.
* log: diminishing returns.
* estimation: ordinary least squares with standard errors and t-values.

Everything an MMM is used for is computed from the fitted model over the modelling window:
contribution per channel, ROI, marginal ROI and the response curve (what if the window's spend were m-times).
The adstock always runs over the full history, so carry-over from before the window is kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def adstock(x: np.ndarray, decay: float) -> np.ndarray:
    out = np.empty(len(x))
    acc = 0.0
    for t, v in enumerate(np.asarray(x, dtype=float)):
        acc = v + (1 - decay) * acc
        out[t] = acc
    return out


def feature(x: np.ndarray, decay: float, scale: float) -> np.ndarray:
    return np.log1p(scale * decay * adstock(x, decay))


@dataclass
class Fit:
    channels: list[str]
    controls: list[str]
    coef: dict[str, float]
    se: dict[str, float]
    r2: float
    window: np.ndarray
    decay: dict[str, float]
    scale: dict[str, float]
    data: pd.DataFrame = field(repr=False)

    def t(self, name: str) -> float:
        return self.coef[name] / self.se[name] if self.se[name] > 0 else 0.0

    def curve(self, ch: str, mults: np.ndarray) -> np.ndarray:
        """Extra KPI over the window if the window's spend of ``ch`` were multiplied by m (relative to m = 0)."""
        x = self.data[ch].to_numpy(dtype=float)
        vals = []
        for m in mults:
            xs = x.copy()
            xs[self.window] *= m
            vals.append(self.coef[ch] * feature(xs, self.decay[ch], self.scale[ch])[self.window].sum())
        vals = np.asarray(vals)
        zero = self.coef[ch] * feature(np.where(self.window, 0.0, x), self.decay[ch], self.scale[ch])[self.window].sum()
        return vals - zero

    def predicted(self) -> np.ndarray:
        """Model prediction for the rows in the window."""
        y = np.full(len(self.data), self.coef["Intercept"])
        for ch in self.channels:
            y = y + self.coef[ch] * feature(self.data[ch].to_numpy(dtype=float), self.decay[ch], self.scale[ch])
        for c in self.controls:
            y = y + self.coef[c] * self.data[c].to_numpy(dtype=float)
        return y[self.window]

    def contribution(self, ch: str) -> float:
        return float(self.curve(ch, np.array([1.0]))[0])

    def spend(self, ch: str) -> float:
        return float(self.data[ch].to_numpy(dtype=float)[self.window].sum())


def fit_mmm(df: pd.DataFrame, kpi: str, channels: list[str], controls: list[str], window: np.ndarray,
            decay: dict[str, float], scale: dict[str, float] | float = 1e-4) -> Fit:
    """OLS fit on the rows in ``window``; features are built over the full history."""
    scale = scale if isinstance(scale, dict) else {c: scale for c in channels}
    cols = {c: feature(df[c].to_numpy(dtype=float), decay[c], scale[c]) for c in channels}
    for c in controls:
        cols[c] = df[c].to_numpy(dtype=float)
    cols["Intercept"] = np.ones(len(df))
    names = list(cols)
    X = np.column_stack([cols[n] for n in names])[window]
    y = df[kpi].to_numpy(dtype=float)[window]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    n, k = X.shape
    sigma2 = float(resid @ resid) / max(n - k, 1)
    cov = sigma2 * np.linalg.pinv(X.T @ X)
    se = np.sqrt(np.clip(np.diag(cov), 0, None))
    r2 = 1 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
    return Fit(channels=channels, controls=controls, coef=dict(zip(names, beta)), se=dict(zip(names, se)), r2=r2,
               window=np.asarray(window, dtype=bool), decay=decay, scale=scale, data=df)


def optimize(curves: dict[str, tuple[np.ndarray, np.ndarray]], spend: dict[str, float],
             lo: float = 0.5, hi: float = 2.0, steps: int = 400) -> dict[str, float]:
    """Reallocate a fixed total budget along response curves (multiplier -> KPI), each channel within [lo, hi].

    Greedy: move small chunks from the channel that loses least to the one that gains most."""
    keys = [k for k in curves if spend.get(k, 0) > 0]
    mult = {k: 1.0 for k in keys}
    chunk = sum(spend[k] for k in keys) / steps
    f = lambda k, m: float(np.interp(m, *curves[k]))
    for _ in range(steps * 4):
        best = worst = None
        for k in keys:
            d = chunk / spend[k]
            if mult[k] + d <= hi:
                g = f(k, mult[k] + d) - f(k, mult[k])
                if best is None or g > best[1]:
                    best = (k, g, d)
            if mult[k] - d >= lo:
                loss = f(k, mult[k]) - f(k, mult[k] - d)
                if worst is None or loss < worst[1]:
                    worst = (k, loss, d)
        if best is None or worst is None or best[0] == worst[0] or best[1] <= worst[1] + 1e-9:
            break
        mult[best[0]] += best[2]
        mult[worst[0]] -= worst[2]
    return mult
