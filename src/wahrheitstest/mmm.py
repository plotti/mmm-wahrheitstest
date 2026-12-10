"""The MMM we use for clients (msmp), applied to the invented truth.

    KPI_t = intercept + controls_t + sum_k beta_k * log(1 + Scale_k * adstock_k(spend_k)_t) + error

* adstock and log: msmp's ``adstockv3f_log`` for the weekly brand (``adstockv3`` with the end-of-data fix;
  ``adstockv3_log`` is the version the client models used until December 2026), ``adstockv2_log`` for the daily
  small advertiser (as in msmp light). Decay and Scale are set by the analyst, not estimated.
* estimation: msmp's ``my_bayes`` with the priors of the client models (mean 0, sd 1e12 for every coefficient),
  i.e. a normal-prior Bayesian regression whose posterior mean is the least-squares fit. Posterior sd = uncertainty.

Everything an MMM is used for is computed from the fitted model over the modelling window:
contribution per channel, ROI, marginal ROI and the response curve (what if the window's spend were m-times).
The adstock always runs over the full history, so carry-over from before the window is kept.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .msmp_core import PRIOR_SD, TRANSFORMS, aliased, bayes_regression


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
    prior: dict[str, tuple[float, float]] = field(default_factory=dict)
    transform: str = "adstockv3f_log"

    def feature(self, ch: str, x: np.ndarray) -> np.ndarray:
        return TRANSFORMS[self.transform](x, self.decay[ch], self.scale[ch])

    def t(self, name: str) -> float:
        """Posterior mean / posterior sd (|t| >= 2 ~ 95 % posterior probability for the sign)."""
        return self.coef[name] / self.se[name] if 0 < self.se[name] < np.inf else 0.0

    def unit(self, ch: str) -> float:
        """KPI over the window per unit of beta (contribution = beta * unit)."""
        x = self.data[ch].to_numpy(dtype=float)
        f = self.feature(ch, x)[self.window].sum()
        f0 = self.feature(ch, np.where(self.window, 0.0, x))[self.window].sum()
        return float(f - f0)

    def curve(self, ch: str, mults: np.ndarray) -> np.ndarray:
        """Extra KPI over the window if the window's spend of ``ch`` were multiplied by m (relative to m = 0)."""
        x = self.data[ch].to_numpy(dtype=float)
        vals = []
        for m in mults:
            xs = x.copy()
            xs[self.window] *= m
            vals.append(self.coef[ch] * self.feature(ch, xs)[self.window].sum())
        vals = np.asarray(vals)
        zero = self.coef[ch] * self.feature(ch, np.where(self.window, 0.0, x))[self.window].sum()
        return vals - zero

    def predicted(self) -> np.ndarray:
        """Model prediction for the rows in the window."""
        y = np.full(len(self.data), self.coef["Intercept"])
        for ch in self.channels:
            y = y + self.coef[ch] * self.feature(ch, self.data[ch].to_numpy(dtype=float))
        for c in self.controls:
            y = y + self.coef[c] * self.data[c].to_numpy(dtype=float)
        return y[self.window]

    def contribution(self, ch: str) -> float:
        return float(self.curve(ch, np.array([1.0]))[0])

    def spend(self, ch: str) -> float:
        return float(self.data[ch].to_numpy(dtype=float)[self.window].sum())


def fit_mmm(df: pd.DataFrame, kpi: str, channels: list[str], controls: list[str], window: np.ndarray,
            decay: dict[str, float], scale: dict[str, float] | float = 1e-4, transform: str = "adstockv3f_log",
            prior_mean: dict[str, float] | None = None, prior_sd: dict[str, float] | None = None) -> Fit:
    """msmp fit on the rows in ``window``; features are built over the full history."""
    scale = scale if isinstance(scale, dict) else {c: scale for c in channels}
    cols = {c: TRANSFORMS[transform](df[c].to_numpy(dtype=float), decay[c], scale[c]) for c in channels}
    for c in controls:
        cols[c] = df[c].to_numpy(dtype=float)
    cols["Intercept"] = np.ones(len(df))
    names = list(cols)
    X = np.column_stack([cols[n] for n in names])[window]
    y = df[kpi].to_numpy(dtype=float)[window]
    m = np.array([(prior_mean or {}).get(n, 0.0) for n in names])
    sd = np.array([(prior_sd or {}).get(n, PRIOR_SD) for n in names])
    # a channel that never varies cannot be told apart from the base (R's lm: NA); drop it, report it as unknown
    order = [names.index(n) for n in ["Intercept", *controls, *channels]]
    drop = np.zeros(len(names), dtype=bool)
    drop[order] = aliased(X[:, order])
    beta, se = np.zeros(len(names)), np.full(len(names), np.inf)
    beta[~drop], se[~drop], r2 = bayes_regression(X[:, ~drop], y, m[~drop], sd[~drop])
    return Fit(channels=channels, controls=controls, coef=dict(zip(names, beta)), se=dict(zip(names, se)), r2=r2,
               window=np.asarray(window, dtype=bool), decay=decay, scale=scale, data=df,
               prior={n: (m[j], sd[j]) for j, n in enumerate(names)}, transform=transform)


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
