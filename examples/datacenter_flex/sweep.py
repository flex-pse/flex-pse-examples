"""Sweep adapter for datacenter_flex. Driven by `tools/sweep.py`.

Study A of the example: the same month (July, 15-minute steps) at each
flexible capacity F and battery size. F = 0 is firm service -- an uncapped site
-- so every other point's cost of flexibility is its objective minus the F = 0
objective at the same battery, and the page turns those into the value of
energizing sooner (`model.value_of_speed`) without another solve.

Each month is a MILP with 4 x 2,976 hall-status binaries, solved by
relax-and-fix on HiGHS in well under a minute. The smoke sweep is 14 days -- the
shortest horizon this repository solves -- at the reference F and battery.
"""

import model

#: The reduced sweep CI runs: firm and 30 MW flexible, with and without the
#: 40 MWh battery, over 14 days.
SMOKE_FLEXIBLE_MW = (0.0, 30.0)
SMOKE_BATTERIES = ("none", "40 MWh")
SMOKE_DAYS = 14


def points(*, smoke: bool = False) -> list[dict]:
    """Return every (flexible MW, battery) pair, firm service first."""
    cfg = model.load_inputs()
    flexible = SMOKE_FLEXIBLE_MW if smoke else cfg["sweep"]["flexible_mw"]
    batteries = SMOKE_BATTERIES if smoke else cfg["sweep"]["batteries"]
    return [
        {"label": f"F={f:g} MW, battery {b}", "flexible_mw": f, "battery": b}
        for b in batteries
        for f in flexible
    ]


def setup(*, smoke: bool = False) -> dict:
    """Load the inputs once; every point builds its own model from them."""
    cfg = model.load_inputs()
    if smoke:
        cfg = {**cfg, "time": {**cfg["time"], "days": SMOKE_DAYS}}
    return cfg


def solve_point(cfg: dict, point: dict):
    """Build, solve and summarize one month at one F and battery.

    Returns:
        ``(frame, summary)`` -- the schedule indexed by timestamp, and the
        scalars that become this point's row in ``summary.parquet``.
    """
    m = model.build_model(cfg, flexible_mw=point["flexible_mw"], battery=point["battery"])
    model.solve_model(m)
    frame = model.results_frame(m)
    stamps = [ts.to_pydatetime() for ts in frame.index]
    report = m.solve_report
    return frame, {
        "flexible_mw": point["flexible_mw"],
        "battery": point["battery"],
        **model.summarize(cfg, m, frame),
        "screening_bound": model.screening_bound(cfg, stamps, point["flexible_mw"]),
        "revenue_per_hall_hour": cfg["revenue_per_hall_hour"],
        "solver": model.SOLVER,
        "strategy": f"relax-and-fix (fix_tol={model.FIX_TOL:g})",
        "termination": "optimal",  # solve_model asserts it
        "relaxation_gap": float(getattr(report, "gap", None) or 0.0),
        "mip_gap": model.MIP_GAP,
    }
