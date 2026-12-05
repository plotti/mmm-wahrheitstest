import numpy as np

from wahrheitstest import experiments as X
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
    assert pulse["sign"] >= 90 > flat["sign"]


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
