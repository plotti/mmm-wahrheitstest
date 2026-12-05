"""The invented truth: data generated from a known formula, so we can check what a model finds.

Weekly brand (five channels):
    downloads_t = 650 + 90 * season_t + sum_k beta_k * hill(adstock_k(spend_k)_t) + noise_t
Daily small advertiser (Google and Meta, a few francs per day):
    customers_t ~ Poisson(base * weekday_t * season_t + sum_k beta_k * hill(adstock_k(spend_k)_t)), counted with error

Budget plans keep the same annual budget per channel; only the timing differs.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

START = pd.Timestamp("2023-01-02")
BASE, SEASON_AMP, NOISE_SD = 650.0, 90.0, 45.0


@dataclass(frozen=True)
class Channel:
    key: str
    label: str
    annual: float          # CHF per year
    decay: float           # share of the effect lost per period
    K: float               # half saturation of the adstocked spend
    alpha: float           # hill shape
    beta: float            # maximum effect per period
    flight_months: tuple[int, ...] | None = None
    model_decay: float = 0.3          # what an analyst would assume


CHANNELS = [
    Channel("tv", "TV", 1_200_000, 0.25, 120_000, 1.5, 350, (3, 4, 9, 10, 11), 0.2),
    Channel("ooh", "OOH", 800_000, 0.40, 80_000, 1.2, 150, (5, 6, 11, 12), 0.3),
    Channel("social", "Social", 500_000, 0.60, 12_000, 1.0, 160, None, 0.3),
    Channel("sea", "SEA", 400_000, 0.90, 6_000, 1.0, 220, None, 0.3),
    Channel("display", "Display", 300_000, 0.70, 10_000, 1.0, 50, None, 0.8),
]
ALWAYS_ON = [c.key for c in CHANNELS if c.flight_months is None]


def geometric_adstock(x: np.ndarray, decay: float) -> np.ndarray:
    out = np.empty(len(x))
    acc = 0.0
    for t, v in enumerate(np.asarray(x, dtype=float)):
        acc = v + (1 - decay) * acc
        out[t] = acc
    return out


def hill(a: np.ndarray, K: float, alpha: float) -> np.ndarray:
    a = np.maximum(np.asarray(a, dtype=float), 0)
    return a ** alpha / (a ** alpha + K ** alpha)


def effect(ch, spend: np.ndarray) -> np.ndarray:
    return ch.beta * hill(geometric_adstock(spend, ch.decay), ch.K, ch.alpha)


# ---------------------------------------------------------------- weekly brand

@dataclass(frozen=True)
class Plan:
    """How budgets vary over time (applies to the always-on channels; TV and OOH run in flights)."""
    name: str
    label: str
    pattern: str = "flat"        # flat | random | rotation | pulse
    amplitude: float = 0.0       # +- share for random / rotation
    block_weeks: int = 13        # how long a level is held; pulse: length of the pause
    years: int = 2               # modelled years (plus one warm-up year)
    move_flights: bool = True    # flights change months every year
    period_weeks: int = 52       # pulse: one pause per channel every period_weeks
    tilt: float = 0.0            # misallocation: flights get (1+tilt)x budget, always-on the rest

    @property
    def weeks(self) -> pd.DatetimeIndex:
        return pd.date_range(START, periods=52 * (self.years + 1), freq="W-MON")

    @property
    def window(self) -> np.ndarray:
        w = np.zeros(52 * (self.years + 1), dtype=bool)
        w[52:] = True
        return w


def annual_budgets(tilt: float = 0.0) -> dict[str, float]:
    base = {c.key: c.annual for c in CHANNELS}
    if not tilt:
        return base
    flights = [c.key for c in CHANNELS if c.flight_months]
    extra = sum(base[k] for k in flights) * tilt
    ao = sum(base[k] for k in ALWAYS_ON)
    return {k: v * (1 + tilt) if k in flights else v * (1 - extra / ao) for k, v in base.items()}


def spend_plan(plan: Plan, rng: np.random.Generator) -> pd.DataFrame:
    w = plan.weeks
    month, year = w.month.to_numpy(), w.year.to_numpy()
    block = np.arange(len(w)) // plan.block_weeks
    a, budgets, out = plan.amplitude, annual_budgets(plan.tilt), {}
    for ch in CHANNELS:
        if ch.flight_months is None:
            active = np.ones(len(w), dtype=bool)
        elif not plan.move_flights:
            active = np.isin(month, ch.flight_months)
        else:
            active = np.zeros(len(w), dtype=bool)
            for y in np.unique(year):
                months = rng.choice(np.arange(1, 13), size=len(ch.flight_months), replace=False)
                active |= (year == y) & np.isin(month, months)
        level = np.ones(len(w))
        if ch.flight_months is None:
            i, n = ALWAYS_ON.index(ch.key), len(ALWAYS_ON)
            if plan.pattern == "random":
                level = rng.choice([1 - a, 1 - a / 2, 1.0, 1 + a / 2, 1 + a], size=block.max() + 1)[block]
            elif plan.pattern == "rotation":
                level = np.where(block % n == i, 1 + a, np.where((block + 1) % n == i, 1 - a, 1.0))
            elif plan.pattern == "pulse":
                pos = np.arange(len(w)) % plan.period_weeks
                start = i * plan.period_weeks // n
                level = np.where((pos >= start) & (pos < start + plan.block_weeks), 0.0, 1.0)
        x = active * level * rng.normal(1, 0.02, len(w))
        for y in np.unique(year):
            sel = year == y
            if x[sel].sum() > 0:
                x[sel] *= budgets[ch.key] / x[sel].sum()
        out[ch.key] = x
    return pd.DataFrame(out, index=w)


def season_of(index: pd.DatetimeIndex) -> np.ndarray:
    return np.cos(2 * np.pi * (index.day_of_year.to_numpy() - 15) / 365.25)


def simulate_spend(spend: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, dict]:
    season = season_of(spend.index)
    effects = {ch.key: effect(ch, spend[ch.key].to_numpy()) for ch in CHANNELS}
    kpi = BASE + SEASON_AMP * season + sum(effects.values()) + rng.normal(0, NOISE_SD, len(spend))
    df = pd.DataFrame({"week": spend.index, "kpi": kpi, "season": season, **spend.to_dict("list")})
    return df, {"effects": effects, "season": SEASON_AMP * season}


def simulate(plan: Plan, seed: int = 0) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    df, sim = simulate_spend(spend_plan(plan, rng), rng)
    sim["window"] = plan.window
    return df, sim


MULTS = np.round(np.arange(0, 4.0001, 0.2), 10)


def true_curve(ch: Channel, spend: np.ndarray, window: np.ndarray, mults=MULTS) -> np.ndarray:
    """True extra KPI over the window if the window's spend were multiplied by m (relative to m = 0)."""
    def total(m):
        xs = spend.copy()
        xs[window] = xs[window] * m
        return effect(ch, xs)[window].sum()
    return np.array([total(m) for m in mults]) - total(0.0)


# ---------------------------------------------------------------- rollout: start after two flat years

HISTORY_WEEKS = 104
PROGRAMS = {"flat": "Weiter wie bisher", "standard": "Pausen übers Jahr verteilt",
            "kickstart": "Kickstart: erste Pausen in 20 Wochen"}


def rollout_spend(program: str, test_weeks: int, rng: np.random.Generator) -> tuple[pd.DataFrame, int]:
    n = 52 + HISTORY_WEEKS + test_weeks
    w = pd.date_range(START, periods=n, freq="W-MON")
    month, t0 = w.month.to_numpy(), 52 + HISTORY_WEEKS
    k = np.arange(n) - t0
    yblock = np.arange(n) // 52
    out = {}
    for ch in CHANNELS:
        level = np.ones(n)
        if ch.flight_months is None:
            active = np.ones(n, dtype=bool)
            if program != "flat":
                i = ALWAYS_ON.index(ch.key)
                for y in range(0, test_weeks + 1, 52):
                    first = i * 8 if (program == "kickstart" and y == 0) else i * 17
                    level[(k >= first + y) & (k < first + y + 4)] = 0
        else:
            active = np.zeros(n, dtype=bool)
            for b in np.unique(yblock):
                months = rng.choice(np.arange(1, 13), size=len(ch.flight_months), replace=False)
                active |= (yblock == b) & np.isin(month, months)
        x = active * level * rng.normal(1, 0.02, n)
        for b in np.unique(yblock):
            sel = yblock == b
            if x[sel].sum() > 0:
                x[sel] *= ch.annual / x[sel].sum()
        out[ch.key] = x
    return pd.DataFrame(out, index=w), t0


# ---------------------------------------------------------------- daily small advertiser

SMALL_BASE = 60.0
WEEKDAY = np.array([0.85, 0.9, 0.95, 1.0, 1.15, 1.35, 0.8])
SMALL_WARMUP = 28


@dataclass(frozen=True)
class SmallChannel:
    key: str
    label: str
    daily: float
    decay: float
    K: float
    alpha: float
    beta: float


SMALL_CHANNELS = [SmallChannel("google", "Google", 20.0, 0.5, 200.0, 1.0, 12.0),
                  SmallChannel("meta", "Meta", 20.0, 0.4, 250.0, 1.0, 7.0)]
SMALL_PLANS = {"flat": "immer an", "switch": "An/Aus, aktive Wochen doppeltes Budget",
               "pause": "An/Aus, normales Budget (Pausen sparen Geld)", "hilo": "Hoch/Tief statt An/Aus",
               "levels": "zufällige Stufen CHF 5–50"}


def small_spend(plan: str, days: int, rng: np.random.Generator) -> pd.DataFrame:
    d = pd.date_range(START - pd.Timedelta(days=SMALL_WARMUP), periods=days + SMALL_WARMUP, freq="D")
    week = np.arange(len(d)) // 7
    phase = week % 4
    out = {}
    for ch in SMALL_CHANNELS:
        noise = rng.normal(1, 0.05, len(d)).clip(0.5)
        high = np.isin(phase, [0, 1]) if ch.key == "google" else np.isin(phase, [0, 2])
        if plan == "flat":
            x = noise
        elif plan in ("switch", "pause"):
            x = high * noise
        elif plan == "hilo":
            x = np.where(high, 35.0, 5.0) * noise
        else:  # levels
            lv = rng.choice([5, 10, 20, 30, 50], size=week.max() + 1, p=[.25, .25, .2, .15, .15])[week]
            x = lv * noise
        if plan == "pause":
            out[ch.key] = x * ch.daily
        else:
            out[ch.key] = x * ch.daily * len(d) / x.sum()
    return pd.DataFrame(out, index=d)


def small_simulate(plan: str, days: int, count_error: float, seed: int) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(seed)
    spend = small_spend(plan, days, rng)
    d = spend.index
    season = 1 + 0.1 * season_of(d)
    effects = {ch.key: effect(ch, spend[ch.key].to_numpy()) for ch in SMALL_CHANNELS}
    lam = SMALL_BASE * WEEKDAY[d.day_of_week.to_numpy()] * season + sum(effects.values())
    measured = rng.poisson(lam) * (1 + rng.normal(0, count_error, len(d)))
    df = pd.DataFrame({"day": d, "kpi": measured, "season": season - 1, **spend.to_dict("list")})
    for j, name in enumerate(["mo", "di", "mi", "do", "fr", "sa"]):
        df[f"wd_{name}"] = (d.day_of_week == j).astype(float)
    window = np.zeros(len(d), dtype=bool)
    window[SMALL_WARMUP:] = True
    return df, {"effects": effects, "window": window}
