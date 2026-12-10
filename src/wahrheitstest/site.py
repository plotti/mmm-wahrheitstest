"""Build docs/index.html (GitHub Pages) from the study results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import experiments as X
from . import msmp_core as C
from . import truth as T

TEMPLATE = Path(__file__).with_name("template.html")
PLANS = {"flat": T.Plan("flat", "gleichbleibend"),
         "shifted": T.Plan("random20", "±20 % zufällig", "random", 0.2, 13),
         "pulse": T.Plan("pulse4y", "4 Wo. Pause pro Jahr", "pulse", 1, 4, 2, True, 52)}
LABELS = {"flat": "Budgets gleich", "shifted": "±20 % verschoben", "pulse": "4 Wochen Pause pro Jahr"}
REC, REC_ALT, REC_TWO = "4 Wo. · 1× pro Jahr", "6 Wo. · 1× pro Jahr", "4 Wo. · 2× pro Jahr"


def _r(a, nd=2):
    return [None if not np.isfinite(v) else round(float(v), nd) for v in np.asarray(a, dtype=float)]


def _design(key: str, plan: T.Plan, seeds: int, n_jobs: int) -> dict:
    df, sim = T.simulate(plan, 0)
    fit = X.fit_weekly(df, plan.window)
    one = X.compare(df, plan.window, fit)
    rb = X.robustness(plan, seeds, n_jobs)
    q = X.quality(rb)
    win = plan.window
    out = {"label": LABELS[key], "weeks": [f"{w:%Y-%m-%d}" for w in df.loc[win, "week"]],
           "spend": {c.key: _r(df.loc[win, c.key], 0) for c in T.CHANNELS},
           "actual": _r(df.loc[win, "kpi"], 1), "r2": round(fit.r2, 3),
           "runs": {c: {"err": _r(rb.loc[rb.channel == c, "err"], 1), "t": _r(rb.loc[rb.channel == c, "t"], 2)}
                    for c in [ch.key for ch in T.CHANNELS]},
           "quality": {"median_abs_err": q["err"], "sign_ok": q["sign"], "false_sure": q["false_sure"]},
           "one_run": [{"key": r["channel"], "roi_true": round(r["roi_true"], 3), "roi_est": round(r["roi_est"], 3),
                        "t": round(r["t"], 2)} for r in one],
           "curves": {r["channel"]: {"spend_year": round(r["spend"] / 2, 0), "m_true": _r(T.MULTS, 2),
                                     "true": _r(r["curve_true"] / 2, 1), "m_est": _r(T.MULTS, 2),
                                     "est": _r(r["curve_est"] / 2, 1)} for r in one}}
    if key == "flat":
        out["predicted"] = _r(fit.predicted(), 1)
    # posterior of the ROI (downloads per CHF 1'000) for every channel, seed 0
    out["posterior"] = {}
    for r in one:
        ch = r["channel"]
        k = fit.unit(ch) / fit.spend(ch) * 1000
        out["posterior"][ch] = {"mu": round(fit.coef[ch] * k, 3), "sd": round(fit.se[ch] * k, 3),
                                "prior_sd": round(fit.prior[ch][1] * k, 3), "truth": round(r["roi_true"], 3)}
    return out


VERSUS_MODELS = ["msmp", "pymc"]


def _versus(results: Path) -> dict | None:
    """msmp (plain regression) against pymc-marketing (full Bayes), if ``wahrheitstest --models`` has been run."""
    if not (results / "model_compare.csv").exists():
        return None
    sm = pd.read_csv(results / "model_compare.csv")
    raw = pd.read_csv(results / "model_compare_runs.csv")
    sm, raw = sm[sm.model.isin(VERSUS_MODELS)], raw[raw.model.isin(VERSUS_MODELS)]
    plans = list(dict.fromkeys(sm["plan"]))
    out = {"seeds": int(raw.seed.nunique()), "plans": [{"key": k, "label": sm.loc[sm.plan == k, "label"].iloc[0]}
                                                       for k in plans], "summary": [], "runs": {}, "decay": {}}
    # decisions: is the order of the always-on channels right, is the best channel found?
    dec = {}
    for (plan, model, seed), g in raw.groupby(["plan", "model", "seed"]):
        g = g.set_index("channel")
        ao = g.loc[T.ALWAYS_ON]
        pairs = [(a, b) for i, a in enumerate(T.ALWAYS_ON) for b in T.ALWAYS_ON[i + 1:]]
        ok = np.mean([np.sign(ao.roi_est[a] - ao.roi_est[b]) == np.sign(ao.roi_true[a] - ao.roi_true[b])
                      for a, b in pairs])
        dec.setdefault((plan, model), []).append((ok, g.roi_est.idxmax() == g.roi_true.idxmax()))
    for r in sm.itertuples():
        d = np.array(dec[(r.plan, r.model)], dtype=float)
        out["summary"].append({"plan": r.plan, "model": r.model, "err": round(r.err, 1), "sign": round(r.sign, 1),
                               "false_sure": round(r.false_sure, 1), "within30": round(r.within30, 1),
                               "flights_err": round(r.flights_err, 1), "r2": round(r.r2, 3),
                               "order": round(float(d[:, 0].mean()) * 100, 0), "best": round(float(d[:, 1].mean()) * 100, 0),
                               "divergences": round(r.divergences, 0), "rhat_max": round(r.rhat_max, 3)})
    for (plan, model), g in raw.groupby(["plan", "model"]):
        out["runs"].setdefault(plan, {})[model] = {c: _r(g.loc[g.channel == c].sort_values("seed").err, 1)
                                                   for c in T.ALWAYS_ON}
    pm = raw[raw.model == "pymc"]
    for plan, g in pm.groupby("plan"):
        out["decay"][plan] = {c: round(float(g.loc[g.channel == c, "decay_est"].median()), 2)
                              for c in [ch.key for ch in T.CHANNELS]}
    # how much the always-on channels' model input moves within the window (sd / mean), median over runs
    out["signal"] = {}
    for exp, plan in X.study_plans():
        if plan.name not in plans:
            continue
        cv = []
        for seed in range(out["seeds"]):
            df, _ = T.simulate(plan, seed)
            for k in T.ALWAYS_ON:
                f = C.adstockv3f_log(df[k].to_numpy(dtype=float), X.DECAYS[k], 1e-4)[plan.window]
                cv.append(f.std() / f.mean())
        out["signal"][plan.name] = round(float(np.median(cv)) * 100, 1)
    if (results / "roas_models.csv").exists():
        rm = pd.read_csv(results / "roas_models.csv")
        out["roas"] = [{"tilt": float(t), "model": m, "median": round(float(g.uplift.median()), 1),
                        "p25": round(float(g.uplift.quantile(.25)), 1), "p75": round(float(g.uplift.quantile(.75)), 1),
                        "best": round(float(g.best.median()), 1), "loss": round(float((g.uplift < 0).mean() * 100), 0),
                        "promised": round(float(g.promised.median()), 1),
                        "n": int(len(g))} for (t, m), g in rm.groupby(["tilt", "model"])]
    if (results / "timing.json").exists():
        out["timing"] = json.loads((results / "timing.json").read_text())
        n = len(X.study_plans()) * 40 + 4 * 40 + len(T.PROGRAMS) * 40 * 11 + 6 * 40      # weekly models on this page
        out["timing"].update(fits=n, hours_pymc=round(n * out["timing"]["pymc_s"] / 3600, 0),
                             seconds_msmp=round(n * out["timing"]["msmp_s"], 0))
    return out


def data(results: Path, seeds: int, n_jobs: int = 4) -> dict:
    st = pd.read_csv(results / "design_study.csv")
    ro = pd.read_csv(results / "rollout.csv")
    rs = pd.read_csv(results / "roas.csv")
    sm = pd.read_csv(results / "small.csv")
    channels = []
    for c in T.CHANNELS:
        weeks_on = len(c.flight_months) * 52 / 12 if c.flight_months else 52
        channels.append({"key": c.key, "label": c.label, "always_on": c.flight_months is None, "annual": c.annual,
                         "model_decay": c.model_decay,
                         "decay": c.decay, "K": c.K, "alpha": c.alpha, "beta": c.beta,
                         "weekly_spend": round(c.annual / weeks_on, 0)})
    plan = PLANS["pulse"]
    df, sim = T.simulate(plan, 0)
    win = plan.window
    eff = {k: np.asarray(v)[win] for k, v in sim["effects"].items()}
    season = np.asarray(sim["season"])[win]
    actual = df.loc[win, "kpi"].to_numpy()
    composition = {"weeks": [f"{w:%Y-%m-%d}" for w in df.loc[win, "week"]], "base": T.BASE,
                   "season": _r(season, 1), "effects": {k: _r(v, 1) for k, v in eff.items()}, "actual": _r(actual, 1),
                   "noise": _r(actual - T.BASE - season - sum(eff.values()), 1)}
    study = [{"exp": r.exp, "design": r.plan, "label": r.label, "pattern": r.pattern, "years": int(r.years),
              "period": int(r.period), "block": int(r.block), "err": round(r.err, 3), "sign": round(r.sign, 2),
              "false_sure": round(r.false_sure, 2), "cost": round(r.cost, 2), "flights_err": round(r.flights_err, 1)}
             for r in st.itertuples()]
    rollout = [{"program": r.program, "label": r.label, "weeks": int(r.weeks), "err": round(r.err, 2),
                "sign": round(r.sign, 2), "false_sure": round(r.false_sure, 2)} for r in ro.itertuples()]
    roas = [{"tilt": float(r.tilt), "mix": r.mix, "plan": r.plan, "median": round(r.median, 2), "p25": round(r.p25, 2),
             "p75": round(r.p75, 2), "loss": round(r.loss, 1), "promised": round(r.promised, 1),
             "best": round(r.best, 2), "n": seeds} for r in rs.itertuples()]
    small = [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()} for row in sm.to_dict("records")]
    return {"channels": channels, "designs": {k: _design(k, p, seeds, n_jobs) for k, p in PLANS.items()},
            "study": study, "rollout": rollout, "roas": roas, "small": small, "small_plans": T.SMALL_PLANS,
            "composition": composition, "versus": _versus(results), "rec": REC, "rec_alt": REC_ALT, "rec_two": REC_TWO, "seeds": seeds,
            "truth": {"base": T.BASE, "season": T.SEASON_AMP, "noise": T.NOISE_SD}}


def build(results: Path, out: Path, seeds: int = 40, n_jobs: int = 4) -> Path:
    payload = json.dumps(data(results, seeds, n_jobs), ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace("/*__DATA__*/null", payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out
