"""A full Bayesian MMM with pymc-marketing, out of the box, as the challenger to msmp.

    KPI_t = intercept + gamma * season_t + sum_k beta_k * logistic(lam_k * geometric_adstock_k(spend_k / max_k)_t) + error

Unlike msmp, carry-over (alpha) and saturation (lam, beta) are estimated per channel, with pymc-marketing's default
priors, and the posterior is sampled with NUTS. Media effects are positive by construction (HalfNormal beta), so the
model can never get the sign wrong; what it can get wrong is the size.

The model is fitted on the rows in ``window`` only (pymc-marketing has no pre-sample history). Response curves are
computed from the posterior draws over the full history, like for msmp and the truth.

Needs the optional dependencies: ``uv sync --extra pymc``.
"""

from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

L_MAX = 8
SAMPLER = {"chains": 4, "draws": 500, "tune": 1000, "target_accept": 0.95, "cores": 1}


@dataclass
class PymcFit:
    channels: list[str]
    r2: float
    window: np.ndarray
    data: pd.DataFrame = field(repr=False)
    alpha: dict[str, np.ndarray] = field(repr=False)        # posterior draws per channel
    lam: dict[str, np.ndarray] = field(repr=False)
    beta: dict[str, np.ndarray] = field(repr=False)
    channel_scale: dict[str, float] = field(repr=False)
    target_scale: float = 1.0
    divergences: int = 0
    rhat: float = 1.0

    def _contrib(self, ch: str, x: np.ndarray) -> np.ndarray:
        """Contribution per draw and period (draws x T), original KPI units."""
        xs = np.asarray(x, dtype=float) / self.channel_scale[ch]
        a = self.alpha[ch][:, None]
        w = a ** np.arange(L_MAX)                                # draws x L
        w = w / w.sum(axis=1, keepdims=True)
        T = len(xs)
        lagged = np.stack([np.concatenate([np.zeros(l), xs[:T - l]]) for l in range(L_MAX)])   # L x T
        ad = w @ lagged                                          # draws x T
        e = np.exp(-self.lam[ch][:, None] * ad)
        return self.beta[ch][:, None] * (1 - e) / (1 + e) * self.target_scale

    def _window_total(self, ch: str, m: float) -> np.ndarray:
        x = self.data[ch].to_numpy(dtype=float).copy()
        x[self.window] *= m
        return self._contrib(ch, x)[:, self.window].sum(axis=1)

    def curve(self, ch: str, mults: np.ndarray) -> np.ndarray:
        zero = self._window_total(ch, 0.0)
        return np.array([float(np.mean(self._window_total(ch, m) - zero)) for m in mults])

    def t(self, ch: str) -> float:
        c = self._window_total(ch, 1.0) - self._window_total(ch, 0.0)
        return float(c.mean() / c.std()) if c.std() > 0 else 0.0

    def decay(self, ch: str) -> float:
        """Posterior mean of the share lost per period (the truth's definition)."""
        return float(1 - self.alpha[ch].mean())


def fit_pymc(df: pd.DataFrame, kpi: str, channels: list[str], controls: list[str], window: np.ndarray,
             seed: int = 0, sampler: dict | None = None) -> PymcFit:
    from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation

    logging.getLogger("pymc").setLevel(logging.ERROR)
    logging.getLogger("pymc_marketing").setLevel(logging.ERROR)
    window = np.asarray(window, dtype=bool)
    d = df.loc[window, channels + controls].reset_index(drop=True)
    d.insert(0, "date", pd.date_range("2000-01-03", periods=len(d), freq="W-MON"))
    y = df.loc[window, kpi].reset_index(drop=True)
    mmm = MMM(date_column="date", channel_columns=channels, target_column=kpi, control_columns=controls or None,
              adstock=GeometricAdstock(l_max=L_MAX), saturation=LogisticSaturation())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mmm.fit(d, y, progressbar=False, random_seed=seed, nuts_sampler="pymc", **(sampler or SAMPLER))
    post = mmm.idata.posterior
    scales = mmm.get_scales_as_xarray()
    draws = lambda v, ch: post[v].sel(channel=ch).to_numpy().ravel()
    target_scale = float(scales["target_scale"])
    mu = post["mu"].mean(("chain", "draw")).to_numpy().ravel() * target_scale
    yv = y.to_numpy(dtype=float)
    r2 = 1 - float(((yv - mu) ** 2).sum()) / float(((yv - yv.mean()) ** 2).sum())
    import arviz as az
    params = ["adstock_alpha", "saturation_lam", "saturation_beta"]
    rh = az.rhat(post.to_dataset()[params])
    rhat = max(float(rh[v].max()) for v in params)
    return PymcFit(channels=channels, r2=r2, window=window, data=df,
                   alpha={c: draws("adstock_alpha", c) for c in channels},
                   lam={c: draws("saturation_lam", c) for c in channels},
                   beta={c: draws("saturation_beta", c) for c in channels},
                   channel_scale={c: float(scales["channel_scale"].sel(channel=c)) for c in channels},
                   target_scale=target_scale, divergences=int(mmm.idata.sample_stats["diverging"].sum()),
                   rhat=rhat)
