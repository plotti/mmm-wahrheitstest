import numpy as np

from wahrheitstest import experiments as X
from wahrheitstest import msmp_core as C
from wahrheitstest import truth as T
from wahrheitstest.mmm import optimize


def test_every_plan_keeps_the_annual_budget():
    for _, plan in X.study_plans()[:8]:
        df, _ = T.simulate(plan, seed=1)
        for ch in T.CHANNELS:
            yearly = df.groupby(df["week"].dt.year)[ch.key].sum()
            np.testing.assert_allclose(yearly.to_numpy(), ch.annual, rtol=1e-9)


def test_pauses_make_always_on_channels_measurable():
    flat = X.quality(X.robustness(T.Plan("flat", "flat"), 8, n_jobs=1))
    pulse = X.quality(X.robustness(T.Plan("p", "p", "pulse", 1, 4, 2, True, 52), 8, n_jobs=1))
    assert pulse["err"] < flat["err"] / 4
    assert pulse["sign"] > flat["sign"] + 15


def test_optimizer_keeps_the_total_budget():
    m = np.linspace(0, 4, 21)
    curves = {"a": (m, 100 * np.log1p(m)), "b": (m, 30 * m)}
    spend = {"a": 1000.0, "b": 1000.0}
    plan = optimize(curves, spend)
    assert abs(sum(plan[k] * spend[k] for k in plan) - 2000) < 1e-6
    assert plan["a"] > 1 > plan["b"]


def test_small_budget_switch_beats_always_on():
    rows = [r for s in range(6) for r in X._small(("switch", 365, 0.1, s))]
    flat = [r for s in range(6) for r in X._small(("flat", 365, 0.1, s))]
    err = lambda rs: np.median([abs(r["err"]) for r in rs if r["channel"] == "google"])
    assert err(rows) < err(flat) / 5


def test_msmp_with_client_priors_is_least_squares():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=100), rng.normal(size=100), np.ones(100)])
    y = X @ [2.0, -1.0, 10.0] + rng.normal(size=100)
    b, se, r2 = C.bayes_regression(X, y, np.zeros(3), np.full(3, C.PRIOR_SD))
    np.testing.assert_allclose(b, np.linalg.lstsq(X, y, rcond=None)[0], atol=1e-8)


def test_adstockv3_inflates_the_last_weeks_and_v3f_does_not():
    a = C.adstockv3(np.full(30, 100.0), 0.3)
    assert abs(a[15] - 100) < 1 and a[-1] > 200
    np.testing.assert_allclose(C.adstockv3f(np.full(30, 100.0), 0.3)[20:], 100, atol=0.1)


def test_a_channel_that_never_varies_is_reported_as_unknown():
    import pandas as pd
    from wahrheitstest.mmm import fit_mmm
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"a": np.full(60, 50.0), "b": rng.gamma(2, 25, 60), "kpi": rng.normal(100, 5, 60)})
    df.loc[0, "a"] = 0.0                     # still constant after the first week, but not exactly collinear
    fit = fit_mmm(df, "kpi", ["a", "b"], [], np.arange(60) >= 10, {"a": 0.9, "b": 0.5})
    assert fit.se["a"] == np.inf and fit.coef["a"] == 0 and fit.t("a") == 0
    assert np.isfinite(fit.se["b"])
