"""All experiments: simulate with a known truth, fit the MMM, compare."""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np
import pandas as pd

from . import truth as T
from .mmm import fit_mmm, optimize

KEYS = [c.key for c in T.CHANNELS]
DECAYS = {c.key: c.model_decay for c in T.CHANNELS}


def _pmap(fn, jobs, n_jobs):
    if n_jobs == 1:
        return [fn(j) for j in jobs]
    with ProcessPoolExecutor(max_workers=n_jobs) as ex:
        return list(ex.map(fn, jobs, chunksize=2))


def fit_weekly(df: pd.DataFrame, window: np.ndarray, transform: str = "adstockv3f_log"):
    return fit_mmm(df, "kpi", KEYS, ["season"], window, DECAYS, transform=transform)


def compare(df: pd.DataFrame, window: np.ndarray, fit) -> list[dict]:
    rows = []
    for ch in T.CHANNELS:
        x = df[ch.key].to_numpy(dtype=float)
        spend = x[window].sum()
        tc = T.true_curve(ch, x, window)
        true_c = float(tc[T.MULTS == 1.0][0])
        est = fit.curve(ch.key, T.MULTS)
        est_c = float(est[T.MULTS == 1.0][0])
        rows.append({"channel": ch.key, "spend": spend, "roi_true": true_c / spend * 1000, "roi_est": est_c / spend * 1000,
                     "err": (est_c / true_c - 1) * 100, "t": fit.t(ch.key), "true_c": true_c, "est_c": est_c,
                     "curve_true": tc, "curve_est": est})
    return rows


def run_plan(args) -> list[dict]:
    plan, seed = args
    df, sim = T.simulate(plan, seed)
    fit = fit_weekly(df, plan.window)
    rows = compare(df, plan.window, fit)
    for r in rows:
        r.update(plan=plan.name, seed=seed, r2=fit.r2)
    return rows


def robustness(plan: T.Plan, seeds: int, n_jobs: int = 4) -> pd.DataFrame:
    res = _pmap(run_plan, [(plan, s) for s in range(seeds)], n_jobs)
    return pd.DataFrame([r for rs in res for r in rs])


def quality(rb: pd.DataFrame, channels=T.ALWAYS_ON) -> dict:
    d = rb[rb["channel"].isin(channels)]
    sign_ok = np.sign(d["roi_est"]) == np.sign(d["roi_true"])
    sure = np.abs(d["t"]) >= 2
    effect = rb.groupby("seed")["true_c"].sum().mean()
    return {"err": float(np.median(np.abs(d["err"]))), "sign": float(sign_ok.mean() * 100),
            "sure": float(sure.mean() * 100), "false_sure": float((sure & ~sign_ok).mean() * 100),
            "within30": float((np.abs(d["err"]) <= 30).mean() * 100), "effect": float(effect)}


# ---------------------------------------------------------------- the plans that are compared

def study_plans() -> list[tuple[str, T.Plan]]:
    out = [("C", T.Plan("flat", "gleichbleibend")),
           ("C", T.Plan("random20", "±20 % zufällig", "random", 0.2, 13)),
           ("C", T.Plan("random50", "±50 % zufällig", "random", 0.5, 13)),
           ("C", T.Plan("rotation20", "±20 % gegenläufig", "rotation", 0.2, 8)),
           ("C", T.Plan("pulse4y", "4 Wo. Pause pro Jahr", "pulse", 1, 4, 2, True, 52))]
    n = len(T.ALWAYS_ON)
    for per, plab in ((52, "1× pro Jahr"), (26, "2× pro Jahr"), (13, "4× pro Jahr")):
        for b in (1, 2, 3, 4, 6):
            starts = [i * per // n for i in range(n)]
            if any(starts[i] + b > starts[i + 1] for i in range(n - 1)) or starts[-1] + b > per:
                continue
            out.append(("E", T.Plan(f"p{per}_{b}", f"{b} Wo. · {plab}", "pulse", 1, b, 2, True, per)))
    for pat, lab, a, b, per in (("random", "±20 % zufällig", 0.2, 13, 52), ("pulse", "4 Wo. Pause pro Jahr", 1, 4, 52)):
        for y in (1, 2, 3, 4):
            out.append(("B", T.Plan(f"y_{pat}_{y}", f"{lab} · {y} J.", pat, a, b, y, True, per)))
    return out


def design_study(seeds: int = 40, n_jobs: int = 4) -> pd.DataFrame:
    rows, refs = [], {}
    for exp, plan in study_plans():
        rb = robustness(plan, seeds, n_jobs)
        if plan.years not in refs:
            refs[plan.years] = quality(robustness(T.Plan("ref", "ref", years=plan.years), seeds, n_jobs))["effect"]
        q = quality(rb)
        fl = quality(rb, ["tv", "ooh"])
        rows.append({"exp": exp, "plan": plan.name, "label": plan.label, "pattern": plan.pattern,
                     "block": plan.block_weeks, "period": plan.period_weeks, "years": plan.years,
                     **q, "flights_err": fl["err"], "cost": max(0.0, (1 - q["effect"] / refs[plan.years]) * 100),
                     "r2": float(rb.groupby("seed")["r2"].first().median())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- msmp against a full Bayesian MMM (pymc-marketing)

MODELS = {"msmp_v3": "msmp mit adstockv3 (bis Dez. 2026)", "msmp": "msmp korrigiert (adstockv3f)",
          "pymc": "pymc-marketing"}


def _model_run(args) -> list[dict]:
    plan, seed, model = args
    df, sim = T.simulate(plan, seed)
    if model == "pymc":
        from .pymc_mmm import fit_pymc
        fit = fit_pymc(df, "kpi", KEYS, ["season"], plan.window, seed=seed)
        extra = {"divergences": fit.divergences, "rhat": fit.rhat}
    else:
        fit = fit_weekly(df, plan.window, "adstockv3_log" if model == "msmp_v3" else "adstockv3f_log")
        extra = {"divergences": 0, "rhat": 1.0}
    rows = compare(df, plan.window, fit)
    for r in rows:
        r.update(plan=plan.name, label=plan.label, seed=seed, model=model, r2=fit.r2, **extra)
        r["decay_est"] = fit.decay(r["channel"]) if model == "pymc" else DECAYS[r["channel"]]
        r["curve_true"], r["curve_est"] = list(np.round(r["curve_true"], 2)), list(np.round(r["curve_est"], 2))
    return rows


def compare_runs(seeds: int = 20, n_jobs: int = 4, models=tuple(MODELS)) -> pd.DataFrame:
    """The core plans with each model on the same simulated data: one row per run and channel."""
    plans = [p for exp, p in study_plans() if exp == "C"]
    jobs = [(p, s, m) for p in plans for s in range(seeds) for m in models]
    return pd.DataFrame([r for rs in _pmap(_model_run, jobs, n_jobs) for r in rs])


def summarize_runs(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (plan, model), g in raw.groupby(["plan", "model"], sort=False):
        q, fl = quality(g), quality(g, ["tv", "ooh"])
        rows.append({"plan": plan, "label": g.label.iloc[0], "model": model, **q, "flights_err": fl["err"],
                     "r2": float(g.groupby("seed").r2.first().median()),
                     "divergences": float(g.groupby("seed").divergences.first().median()),
                     "rhat_max": float(g.rhat.max())})
    order = {m: i for i, m in enumerate(MODELS)}
    out = pd.DataFrame(rows)
    return out.sort_values(["plan", "model"], key=lambda c: c.map(order) if c.name == "model" else c.map(
        {p: i for i, p in enumerate(dict.fromkeys(raw.plan))})).reset_index(drop=True)


# ---------------------------------------------------------------- how fast after the start?

def _rollout(args) -> list[dict]:
    program, seed, checkpoints = args
    rng = np.random.default_rng(seed)
    spend, t0 = T.rollout_spend(program, max(checkpoints), rng)
    full, _ = T.simulate_spend(spend, rng)
    rows = []
    for cp in checkpoints:
        df = full.iloc[: t0 + cp].reset_index(drop=True)
        window = np.zeros(len(df), dtype=bool)
        window[52:] = True
        for r in compare(df, window, fit_weekly(df, window)):
            rows.append({"program": program, "seed": seed, "weeks": cp, "channel": r["channel"],
                         "err": r["err"], "roi_est": r["roi_est"], "roi_true": r["roi_true"], "t": r["t"],
                         "true_c": r["true_c"]})
    return rows


def rollout_study(seeds: int = 40, checkpoints=(0, 4, 8, 13, 17, 21, 26, 39, 52, 78, 104), n_jobs: int = 4):
    raw = pd.DataFrame([r for rs in _pmap(_rollout, [(p, s, tuple(checkpoints)) for p in T.PROGRAMS
                                                     for s in range(seeds)], n_jobs) for r in rs])
    rows = []
    for (p, wk), g in raw.groupby(["program", "weeks"]):
        q = quality(g)
        rows.append({"program": p, "label": T.PROGRAMS[p], "weeks": int(wk),
                     **{k: v for k, v in q.items() if k != "effect"}})
    return pd.DataFrame(rows).sort_values(["program", "weeks"]).reset_index(drop=True)


# ---------------------------------------------------------------- what does it earn? (ROAS)

MIX = {0.0: "gut verteilt", 0.2: "typisch", 0.4: "deutlich schief"}


def _roas(args) -> dict:
    plan, seed, *model = args
    model = model[0] if model else "msmp"
    df, sim = T.simulate(plan, seed)
    if model == "pymc":
        from .pymc_mmm import fit_pymc
        t0 = time.time()
        fit = fit_pymc(df, "kpi", KEYS, ["season"], plan.window, seed=seed)
    else:
        t0 = time.time()
        fit = fit_weekly(df, plan.window)
    seconds = time.time() - t0
    rows = compare(df, plan.window, fit)
    spend = {r["channel"]: r["spend"] for r in rows}
    true_c = {r["channel"]: (T.MULTS, r["curve_true"]) for r in rows}
    est_c = {r["channel"]: (T.MULTS, r["curve_est"]) for r in rows}
    f = lambda c, k, m: float(np.interp(m, *c[k]))
    now = sum(f(true_c, k, 1.0) for k in true_c)
    gain = lambda mult: sum(f(true_c, k, mult.get(k, 1.0)) - f(true_c, k, 1.0) for k in true_c)
    plan_model, plan_best = optimize(est_c, spend), optimize(true_c, spend)
    promised = sum(f(est_c, k, plan_model.get(k, 1.0)) - f(est_c, k, 1.0) for k in est_c) / max(
        1e-9, sum(f(est_c, k, 1.0) for k in est_c))
    return {"plan": plan.pattern, "tilt": plan.tilt, "seed": seed, "model": model, "seconds": seconds,
            "uplift": gain(plan_model) / now * 100,
            "best": gain(plan_best) / now * 100, "promised": promised * 100}


def roas_study(seeds: int = 40, n_jobs: int = 4) -> pd.DataFrame:
    jobs = []
    for tilt in MIX:
        for base in (T.Plan("flat", "gleichbleibend"), T.Plan("pulse", "Pausen", "pulse", 1, 4, 2, True, 52)):
            jobs += [(replace(base, tilt=tilt), s) for s in range(seeds)]
    raw = pd.DataFrame(_pmap(_roas, jobs, n_jobs))
    rows = []
    for (tilt, plan), g in raw.groupby(["tilt", "plan"]):
        rows.append({"tilt": tilt, "mix": MIX[tilt], "plan": plan, "median": g.uplift.median(),
                     "p25": g.uplift.quantile(.25), "p75": g.uplift.quantile(.75),
                     "loss": (g.uplift < 0).mean() * 100, "promised": g.promised.median(), "best": g.best.median()})
    return pd.DataFrame(rows)


def roas_models(seeds: int = 20, n_jobs: int = 4, tilts=(0.2, 0.4), models=("msmp", "pymc")) -> pd.DataFrame:
    """Budget reallocation after each model, pause plan, same data: what does the simpler model cost in ROAS?"""
    jobs = [(replace(T.Plan("pulse", "Pausen", "pulse", 1, 4, 2, True, 52), tilt=t), s, m)
            for t in tilts for s in range(seeds) for m in models]
    return pd.DataFrame(_pmap(_roas, jobs, n_jobs))


# ---------------------------------------------------------------- small budgets (daily)

def _small(args) -> list[dict]:
    plan, days, err, seed = args
    df, sim = T.small_simulate(plan, days, err, seed)
    w = sim["window"]
    keys = [c.key for c in T.SMALL_CHANNELS]
    scale = {k: 0.5 / max(float(np.median(df.loc[df[k] > 0, k])), 1e-9) for k in keys}
    controls = [c for c in df.columns if c.startswith("wd_")] + ["season"]
    fit = fit_mmm(df, "kpi", keys, controls, w, {k: 0.5 for k in keys}, scale, transform="adstockv2_log")
    rows = []
    for ch in T.SMALL_CHANNELS:
        x = df[ch.key].to_numpy(dtype=float)
        tc = T.true_curve(ch, x, w, np.array([0.0, 1.0, 2.0]))
        ec = fit.curve(ch.key, np.array([0.0, 1.0, 2.0]))
        sp = x[w].sum()
        rows.append({"plan": plan, "days": days, "count_error": err, "seed": seed, "channel": ch.key,
                     "true_cpa": sp / tc[1], "est_cpa": sp / ec[1] if ec[1] > 0 else np.inf,
                     "err": (ec[1] / tc[1] - 1) * 100, "t": fit.t(ch.key), "true_c": tc[1], "est_c": ec[1],
                     "mcpa_err": ((ec[2] - ec[1]) / (tc[2] - tc[1]) - 1) * 100})
    return rows


def small_study(plans=("flat", "switch", "pause", "hilo", "levels"), months=(3, 6, 12), errors=(0.1, 0.25),
                seeds: int = 40, n_jobs: int = 4) -> pd.DataFrame:
    jobs = [(p, int(m * 30.4), e, s) for p in plans for m in months for e in errors for s in range(seeds)]
    raw = pd.DataFrame([r for rs in _pmap(_small, jobs, n_jobs) for r in rs])
    raw["months"] = (raw["days"] / 30.4).round().astype(int)
    keys = ["plan", "months", "count_error", "seed"]
    g, m = raw[raw.channel == "google"].set_index(keys), raw[raw.channel == "meta"].set_index(keys)
    pair = pd.DataFrame({"total_err": ((g.est_c + m.est_c) / (g.true_c + m.true_c) - 1).abs() * 100,
                         "rank_ok": ((g.est_cpa < m.est_cpa) == (g.true_cpa < m.true_cpa)) * 100,
                         "google_err": g.err.abs(), "meta_err": m.err.abs(), "google_mcpa_err": g.mcpa_err.abs()})
    out = pair.groupby(level=["plan", "months", "count_error"]).agg(
        total_err=("total_err", "median"), rank_ok=("rank_ok", "mean"), google_err=("google_err", "median"),
        meta_err=("meta_err", "median"), google_mcpa_err=("google_mcpa_err", "median")).reset_index()
    out["true_cpa_google"] = float(raw[raw.channel == "google"].true_cpa.median())
    out["true_cpa_meta"] = float(raw[raw.channel == "meta"].true_cpa.median())
    return out
