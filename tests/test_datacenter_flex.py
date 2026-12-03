"""The data center example still solves, and still says what it claims.

Every solve here is a 14-day horizon in July -- the shortest this repository
solves -- at 15-minute steps: 4 x 1,344 hall-status binaries, relax-and-fix on
HiGHS, a few seconds each. The assertions are about the example's claims:

* a hall that is off draws nothing, and the grid import never exceeds the cap;
* revenue is exactly R times the hall-hours run;
* a battery reduces the hall-hours a cap forces off;
* the optimized cost of flexibility stays under the no-optimizer screening
  bound (shutting whole halls is always feasible);
* ``config.json`` is current and rebuilds the model.

Not covered here: the full month the sweep solves, and the design study
(``model.build_design``, ~43k binaries), which runs locally from the notebook.
The design model's *construction* is tested, since that is where spec drift
would surface.
"""

import json

import pytest

pytest.importorskip("flexops", reason="needs the flex-pse environment")

from conftest import EXAMPLES_ROOT, load_example_module

EXAMPLE = EXAMPLES_ROOT / "datacenter_flex"
DAYS = 14
F_MW = 30.0


@pytest.fixture(scope="module")
def model():
    """The example's ``model`` module, under a name unique to this example."""
    return load_example_module(EXAMPLE)


@pytest.fixture(scope="module")
def cfg(model):
    return model.load_inputs()


def _solve(model, cfg, flexible_mw, battery):
    m = model.build_model(cfg, flexible_mw=flexible_mw, battery=battery, days=DAYS)
    model.solve_model(m)
    frame = model.results_frame(m)
    return m, frame, model.summarize(cfg, m, frame)


@pytest.fixture(scope="module")
def runs(model, cfg):
    """Firm and 30 MW flexible, each without and with the 40 MWh battery."""
    return {
        (f, b): _solve(model, cfg, f, b)
        for f in (0.0, F_MW)
        for b in ("none", "40 MWh")
    }


def test_firm_service_never_shuts_a_hall(runs, cfg):
    for battery in ("none", "40 MWh"):
        _, frame, summary = runs[(0.0, battery)]
        assert summary["hall_hours_off"] == pytest.approx(0.0)
        assert (frame["halls_running"] == cfg["halls"]["count"]).all()


def test_import_respects_the_cap(runs):
    for _, frame, _ in runs.values():
        assert (frame["grid_import_mw"] <= frame["cap_mw"] + 1e-6).all()


def test_the_cap_forces_shutdowns_and_an_off_hall_draws_nothing(runs, cfg, model):
    m, _, summary = runs[(F_MW, "none")]
    assert summary["hall_hours_off"] > 0
    import pyomo.environ as pyo

    for t in m.time_block.time_index:
        for hall in m.site.hall.values():
            if pyo.value(hall.status[t]) < 0.5:
                assert pyo.value(hall.power_electrical[t]) == pytest.approx(0.0, abs=1e-6)
                assert pyo.value(hall.heat_output[t]) == pytest.approx(0.0, abs=1e-6)


def test_revenue_is_r_times_hall_hours(runs, cfg):
    dt_h = cfg["time"]["time_step_minutes"] / 60
    for _, frame, summary in runs.values():
        hall_hours = frame["halls_running"].sum() * dt_h
        assert summary["revenue"] == pytest.approx(cfg["revenue_per_hall_hour"] * hall_hours, rel=1e-6)


def test_a_battery_keeps_halls_running(runs):
    without = runs[(F_MW, "none")][2]["hall_hours_off"]
    with_battery = runs[(F_MW, "40 MWh")][2]["hall_hours_off"]
    assert with_battery < without


def test_cost_of_flexibility_is_under_the_screening_bound(runs, cfg, model):
    _, frame, _ = runs[(F_MW, "none")]
    stamps = [ts.to_pydatetime() for ts in frame.index]
    bound = model.screening_bound(cfg, stamps, F_MW)
    for battery in ("none", "40 MWh"):
        c_flex = runs[(F_MW, battery)][2]["objective"] - runs[(0.0, battery)][2]["objective"]
        assert 0 <= c_flex <= bound * (1 + 1e-6), (battery, c_flex, bound)


def test_value_of_speed_is_monotone_in_acceleration(runs, cfg, model):
    rows = [
        {**summary, "flexible_mw": f, "battery": b}
        for (f, b), (_, _, summary) in runs.items()
    ]
    slow = {(r["flexible_mw"], r["battery"]): r["v"] for r in model.value_of_speed(cfg, rows, k=0.05)}
    fast = {(r["flexible_mw"], r["battery"]): r["v"] for r in model.value_of_speed(cfg, rows, k=0.2)}
    assert fast[(F_MW, "none")] > slow[(F_MW, "none")] > 0
    assert slow[(0.0, "none")] == pytest.approx(0.0)


def test_committed_config_is_current_and_rebuilds(model):
    committed = json.loads((EXAMPLE / "config.json").read_text())
    # Written beside the example so the tariff path resolves the same way.
    scratch = EXAMPLE / "_config_check.json"
    try:
        model.write_config(path=scratch)
        emitted = json.loads(scratch.read_text())
    finally:
        scratch.unlink(missing_ok=True)
    assert emitted == committed, "config.json is stale: run python examples/datacenter_flex/model.py"
    m = model.build_from_config()
    assert hasattr(m.site, "halls_running")
    assert hasattr(m.site, "air_cooling_load")


def test_design_study_builds(model, cfg):
    import pyomo.environ as pyo

    dm = model.build_design(cfg, halls=1)
    assert len(list(dm.horizon.keys())) == len(cfg["design"]["years"]) * len(cfg["design"]["months"])
    assert dm.annualized_cost.active
    binaries = sum(1 for v in dm.component_data_objects(pyo.Var) if v.is_binary())
    steps = cfg["design"]["days"] * 24 * 60 // cfg["time"]["time_step_minutes"]
    assert binaries == len(list(dm.horizon.keys())) * steps
