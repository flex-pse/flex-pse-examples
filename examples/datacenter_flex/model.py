"""Data center flexibility: speed to power, and designing for a flexible connection.

The problem. A developer asks the utility for ``P_req`` MW of firm service and
is told the full amount needs a transmission upgrade that takes years. A
**flexible interconnection** energizes the site sooner in exchange for a
dynamic cap: the site may draw ``P_req`` most of the time, but only
``P_firm = P_req - F`` during the grid's constrained hours. Two questions
follow (flex-pse#134):

1. **Speed to power.** Is energizing ``dm(F)`` months sooner worth the
   shutdowns -- or the storage -- it takes to live under the cap?
2. **Design for flex.** How much battery should cover that flexibility instead
   of shutting compute down?

The plant is built from flex-pse 0.4.0's data center units on one
``PlantBlock`` (``site``):

* **Halls.** ``K`` zone-aggregated hall groups, each a ``Server`` with
  ``unit_commitment.status``. A hall that is off draws nothing and releases no
  heat; one that is on draws its idle power plus a utilization-dependent part,
  plus a linear loss for the PDU, UPS and transformer chain
  (``pdu_loss_fraction``). Utilization is data (a diurnal profile), so the only
  operational lever on a hall is on/off.
* **House load.** Lighting, offices, controls: an always-on draw, built as a
  ``Server`` at a constant ``idle_power`` with no status. Its heat goes to the
  CRAHs like everything else in the room.
* **Cooling.** Air-side heat goes to ``SpaceCooling`` CRAHs (COP 3.5);
  liquid-loop heat to a chiller plant (``SpaceCooling`` at COP 6). The
  ``cooling_loads`` extension ties each cooling unit's load to the heat the
  servers release, so a hall shut down takes its cooling with it.
* **Battery.** An optional ``BatteryModel``, cyclic over the horizon.
* **Grid.** ``GridConnection`` with ``max_import`` set to the cap series and
  ``max_export = 0``: the data center never sells back.
* **Revenue.** ``R`` USD per hall per hour it runs, credited by the
  ``compute_revenue`` extension as a negative scalar cost on the halls'
  status. It stands in for a ``Product`` priced per hour of service until
  flex-pse has a service stream to price.

The objective is ``FlexCosting.aggregate_operating_cost``: the tariff bill
minus compute revenue. ``R`` is far above the energy price, so a hall is shut
down only when the cap leaves no other way -- discharging the battery is always
cheaper while it has charge.

**Study A (the sweep).** One month at 15-minute steps, July, at each flexible
MW ``F`` and battery size. ``F = 0`` is the uncapped site, so the cost of
flexibility is ``C_flex(F, b) = J(F, b) - J(0, b)`` with no extra solve, and
:func:`value_of_speed` turns it into ``V(F)``: the discounted margin of the
months gained, less ``C_flex`` in the summer months the cap binds, less the
battery's capital. :func:`screening_bound` is the no-optimizer check: shutting
whole halls is always feasible, so the optimized ``C_flex`` can never exceed
the revenue those shutdowns forfeit.

**Study B (design).** :func:`design_spec` sizes the battery with
``flexdesign`` over ten years, modeled in two planning years of five, each
with four representative 14-day intervals (January, April, July, October,
weighted three months each). The battery's power follows its energy at a fixed
duration (``battery_duration`` extension), since ``BatteryModel`` has no power
sizing variable.

**The cap is synthetic.** Real day-ahead operating limits are not public, so
the constrained hours are summer (June-September) weekday evenings, 16:00 to
21:00, at ``P_firm + depth * F``. That is ~5 % of a year's hours. Every
number in ``inputs.json`` and ``tariff.json`` is an illustrative placeholder.
"""

import json
import math
import warnings
from datetime import date, datetime, timedelta
from pathlib import Path

import flexops
import pyomo.environ as pyo

# By package path, not as a sibling module: the extension elements in
# config.json name these functions by where they were imported from.
from flex_pse_examples.examples.datacenter_flex.extensions import (
    battery_duration,
    compute_revenue,
    cooling_loads,
)
from flexcore.config.schema import UnitCommitmentConfig
from flexops import (
    BatteryModel,
    FlexCosting,
    GridConnection,
    PlantBlock,
    Server,
    SpaceCooling,
    TimeBlock,
)
from pyomo.environ import units as pyunits

HERE = Path(__file__).parent
INPUTS_PATH = HERE / "inputs.json"
TARIFF_PATH = HERE / "tariff.json"
#: The emitted flex-pse spec of the reference case. Written by
#: :func:`write_config`, never by hand.
CONFIG_PATH = HERE / "config.json"

#: Which solver :func:`solve_model` asks for. ``get_solver`` falls through its
#: own priority list if this one is not installed.
SOLVER = "highs"
#: Relative MIP gap for the fixed problem relax-and-fix hands the solver.
MIP_GAP = 0.002
#: Wall-clock ceiling per solve, seconds.
TIME_LIMIT_S = 1800
#: A relaxed hall status below this is fixed off, above ``1 - FIX_TOL`` on.
FIX_TOL = 0.1

MW = 1000.0  # kW per MW


# --------------------------------------------------------------------------
# Inputs


def load_inputs(path=None) -> dict:
    """Load and validate the example's problem instance.

    Args:
        path: Path to an inputs JSON; defaults to :data:`INPUTS_PATH`.

    Returns:
        The parsed inputs dict.

    Raises:
        ValueError: If the battery options, sweep or design reference something
            undefined, or the halls cannot fit under the requested capacity.
    """
    cfg = json.loads(Path(path or INPUTS_PATH).read_text())
    options = cfg["battery"]["options"]
    for name in cfg["sweep"]["batteries"]:
        if name not in options:
            raise ValueError(f"sweep battery {name!r} is not one of {sorted(options)}")
    if cfg["time"]["days"] < 14 or cfg["design"]["days"] < 14:
        raise ValueError("horizons are at least 14 days in this example")
    peak = site_peak_kw(cfg)
    if peak > cfg["site"]["requested_mw"] * MW:
        raise ValueError(
            f"the site's peak draw, {peak / MW:.1f} MW, is above the requested "
            f"{cfg['site']['requested_mw']} MW: no cap would ever be slack"
        )
    return cfg


def site_peak_kw(cfg: dict, utilization: float | None = None) -> float:
    """Return the whole site's draw with every hall on, at a utilization.

    The same arithmetic the model does, in closed form: hall draw with chain
    losses, the house load, and the two cooling plants' compressor and
    ancillary power. Used to check the instance and by :func:`screening_bound`.

    Args:
        cfg: The loaded inputs.
        utilization: Hall utilization; defaults to the profile's peak.

    Returns:
        Site draw in kW.
    """
    halls = cfg["halls"]
    if utilization is None:
        utilization = halls["utilization_mean"] + halls["utilization_swing"]
    return halls["count"] * hall_with_cooling_kw(cfg, utilization) + house_with_cooling_kw(cfg)


def hall_with_cooling_kw(cfg: dict, utilization: float) -> float:
    """Return one running hall's draw plus the cooling its heat needs, kW."""
    halls, cool = cfg["halls"], cfg["cooling"]
    it = (halls["idle_mw"] + (halls["peak_mw"] - halls["idle_mw"]) * utilization) * MW
    air, liquid = (1 - halls["liquid_fraction"]) * it, halls["liquid_fraction"] * it
    return (
        it * (1 + halls["chain_loss_fraction"])
        + air * (1 / cool["crah"]["cop"] + cool["crah"]["ancillary_intensity"])
        + liquid * (1 / cool["chiller"]["cop"] + cool["chiller"]["ancillary_intensity"])
    )


def house_with_cooling_kw(cfg: dict) -> float:
    """Return the house load plus the CRAH power its heat needs, kW."""
    crah = cfg["cooling"]["crah"]
    house = cfg["house_load_mw"] * MW
    return house * (1 + 1 / crah["cop"] + crah["ancillary_intensity"])


def time_stamps(start: str, days: int, step_minutes: int) -> list[datetime]:
    """Return the start of every step in ``[start, start + days)``."""
    first = datetime.fromisoformat(str(start))
    n = days * 24 * 60 // step_minutes
    return [first + timedelta(minutes=i * step_minutes) for i in range(n)]


def utilization_profile(stamps, mean: float, swing: float) -> list[float]:
    """Return the halls' diurnal utilization: ``mean + swing``, peaking at 15:00.

    Args:
        stamps: Step start times.
        mean: Average utilization.
        swing: Amplitude of the daily cycle.

    Returns:
        One utilization per step, each in ``[0, 1]``.
    """
    out = []
    for s in stamps:
        hour = s.hour + s.minute / 60
        # Rounded so the emitted spec is the same on every platform: math.cos can
        # differ in the last bit between libms, and config.json is compared exactly.
        value = mean + swing * math.cos(2 * math.pi * (hour - 15) / 24)
        out.append(round(min(1.0, max(0.0, value)), 6))
    return out


def capped(stamp: datetime, cap_cfg: dict) -> bool:
    """Whether the synthetic cap binds in the step starting at ``stamp``."""
    lo, hi = cap_cfg["months"]
    return (
        lo <= stamp.month <= hi
        and (not cap_cfg["weekdays_only"] or stamp.weekday() < 5)
        and cap_cfg["hour_start"] <= stamp.hour < cap_cfg["hour_end"]
    )


def cap_series_kw(cfg: dict, stamps, flexible_mw: float) -> list[float]:
    """Return the import limit at each step for ``F = flexible_mw``.

    ``P_req`` outside the constrained windows; ``P_firm + depth * F`` inside
    them. ``F = 0`` gives a flat ``P_req``: firm service.

    Args:
        cfg: The loaded inputs.
        stamps: Step start times.
        flexible_mw: F, the flexible part of the request, MW.

    Returns:
        One limit per step, kW.
    """
    p_req = cfg["site"]["requested_mw"] * MW
    low = p_req - (1 - cfg["cap"]["depth"]) * flexible_mw * MW
    return [low if capped(s, cfg["cap"]) else p_req for s in stamps]


# --------------------------------------------------------------------------
# The model


def build_model(
    cfg: dict,
    *,
    flexible_mw: float = 0.0,
    battery: str = "none",
    start: str | None = None,
    days: int | None = None,
    utilization_mean: float | None = None,
    sizing: bool = False,
):
    """Build the data center model.

    Args:
        cfg: The loaded inputs (:func:`load_inputs`).
        flexible_mw: F, MW of the request that is flexible. ``0`` is firm
            service, an uncapped site.
        battery: A key of ``battery.options``; ``"none"`` builds no battery.
        start: First day, ISO; defaults to ``time.start_date``.
        days: Horizon length; defaults to ``time.days``.
        utilization_mean: Overrides the halls' mean utilization (load growth).
        sizing: Build the battery for a design study: its power follows
            ``energy_capacity`` at ``design.battery_duration_hours``, and
            ``battery`` gives only the starting size.

    Returns:
        A built ``pyo.ConcreteModel`` with ``objective`` (tariff bill minus
        compute revenue) and the plant on ``m.site``.
    """
    start = start or cfg["time"]["start_date"]
    days = days or cfg["time"]["days"]
    step = cfg["time"]["time_step_minutes"]
    stamps = time_stamps(start, days, step)
    halls, cool = cfg["halls"], cfg["cooling"]
    mean = halls["utilization_mean"] if utilization_mean is None else utilization_mean
    util = utilization_profile(stamps, mean, halls["utilization_swing"])

    m = pyo.ConcreteModel(name="datacenter_flex")
    first = date.fromisoformat(str(start)[:10])
    m.time_block = TimeBlock(
        start_date=first.isoformat(),
        end_date=(first + timedelta(days=days)).isoformat(),
        time_step=step * pyunits.min,
    )
    # A file, not the parsed rows: a spec can name a tariff file but not hold one.
    m.costing = FlexCosting(time_block=m.time_block, tariff_file=str(TARIFF_PATH))
    m.site = PlantBlock(time_block=m.time_block)
    site = m.site

    # Halls: on/off servers. rated_power is the big-M on the status links, so
    # it only has to sit above the hall's largest draw.
    rated_kw = halls["peak_mw"] * MW * (1 + halls["chain_loss_fraction"]) * 1.05
    site.hall = Server(
        range(halls["count"]),
        utilization=util,
        idle_power=halls["idle_mw"] * MW * pyunits.kW,
        peak_power=halls["peak_mw"] * MW * pyunits.kW,
        pdu_loss_fraction=halls["chain_loss_fraction"],
        liquid_fraction=halls["liquid_fraction"],
        unit_commitment=UnitCommitmentConfig(status=True),
        rated_power=rated_kw * pyunits.kW,
        costing_package=m.costing,
    )
    # House load: always on, a constant draw whose heat lands in the room.
    site.house = Server(
        utilization=[0.0] * len(stamps),
        idle_power=cfg["house_load_mw"] * MW * pyunits.kW,
        peak_power=cfg["house_load_mw"] * MW * pyunits.kW,
        pdu_loss_fraction=0.0,
        costing_package=m.costing,
    )
    site.crah = SpaceCooling(
        cop=cool["crah"]["cop"],
        ancillary_intensity=cool["crah"]["ancillary_intensity"],
        costing_package=m.costing,
    )
    site.chiller = SpaceCooling(
        cop=cool["chiller"]["cop"],
        ancillary_intensity=cool["chiller"]["ancillary_intensity"],
        costing_package=m.costing,
    )

    option = cfg["battery"]["options"].get(battery)
    if battery not in cfg["battery"]["options"]:
        raise ValueError(f"unknown battery {battery!r}; one of {sorted(cfg['battery']['options'])}")
    if option is not None or sizing:
        b = cfg["battery"]
        energy_kwh = (option or {"energy_mwh": 0.0})["energy_mwh"] * MW
        if sizing:
            # The power limits become loose bounds; battery_duration ties the
            # real limit to the sized energy.
            power_kw = cfg["design"]["battery_upper_mwh"] * MW / cfg["design"]["battery_duration_hours"]
        else:
            power_kw = option["power_mw"] * MW
        site.battery = BatteryModel(
            energy_capacity=max(energy_kwh, 1.0) * pyunits.kWh,
            power_charge_max=power_kw * pyunits.kW,
            power_discharge_max=power_kw * pyunits.kW,
            eta_charge=b["eta_charge"],
            eta_discharge=b["eta_discharge"],
            soc_min=b["soc_min"],
            soc_max=b["soc_max"],
            initial_soc=b["initial_soc"],
            cyclic=True,
            # A design study solves for the starting charge too; flexdesign
            # refuses a fixed initial state.
            fix_initial_state=not sizing,
            costing_package=m.costing,
        )

    site.grid = GridConnection(
        max_import=[c * pyunits.kW for c in cap_series_kw(cfg, stamps, flexible_mw)],
        max_export=0.0 * pyunits.kW,
    )

    cooling_loads(m, plant="site", servers=["hall", "house"], air="crah", liquid="chiller")
    compute_revenue(m, plant="site", halls="hall", revenue_per_hour=cfg["revenue_per_hall_hour"])
    if sizing:
        battery_duration(m, unit="site.battery", hours=cfg["design"]["battery_duration_hours"])

    m.costing.cost_process()
    m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost, sense=pyo.minimize)
    # Plain attributes, for reporting; a model rebuilt from config.json lacks them.
    m.flexible_mw = flexible_mw
    m.battery_name = battery
    return m


def solve_model(m, *, exact: bool = False, prefer: str | None = None, tol: float = FIX_TOL):
    """Solve ``m``, by relax-and-fix unless ``exact``.

    Relax-and-fix (``flexcore.solvers.RelaxAndFix``) solves the relaxation with
    every hall status in ``[0, 1]``, fixes the ones it already decided, and
    solves the rest as a MILP. Under this cap most steps are decided by the
    relaxation, so it is fast and close; ``exact=True`` solves the whole MILP.

    Args:
        m: A model from :func:`build_model` (or a design model).
        exact: Solve the full MILP instead.
        prefer: Overrides :data:`SOLVER`.
        tol: Relax-and-fix's fixing tolerance.

    Returns:
        The Pyomo results object; the facade's report is kept on
        ``m.solve_report``. Raises if the solve is not optimal.
    """
    from flexcore.solvers import RelaxAndFix, get_solver
    from pyomo.opt import assert_optimal_termination

    strategy = None if exact else RelaxAndFix(fix_tol=tol)
    solver = get_solver(model=m, prefer=prefer or SOLVER, strategy=strategy)
    results = solver.solve(m, mip_gap=MIP_GAP, time_limit=TIME_LIMIT_S)
    m.solve_report = solver.last_report
    assert_optimal_termination(results)
    # An idle import reads as a few nanowatts either side of zero, and EECO
    # warns on any negative draw it is asked to bill.
    for var in m.component_data_objects(pyo.Var, descend_into=True):
        if (
            var.parent_component().local_name == "aggregate_power"
            and var.value is not None
            and abs(var.value) < 1e-6
        ):
            var.set_value(0.0, skip_validation=True)
    return results


def results_frame(m):
    """Return the solved schedule as a DataFrame indexed by timestamp (MW).

    Args:
        m: A solved model from :func:`build_model` or :func:`build_from_config`.

    Returns:
        Grid import and its cap, the site, IT and cooling draw, the number of
        halls running, battery charge/discharge and SOC, and the energy price.
    """
    import pandas as pd
    from flexops.costing import load_tariff, price_series

    tb = m.time_block
    ti = list(tb.time_index)
    site = m.site
    halls = list(site.hall.values())
    limit = site.grid.find_component("grid_import_max_limit")
    data = {
        "grid_import_mw": [pyo.value(site.grid.grid_import[t]) / MW for t in ti],
        # The GridConnection's import limit, read back off its constraint so a
        # model rebuilt from config.json reports the same cap.
        "cap_mw": [
            (pyo.value(limit[t].upper) / MW) if limit is not None else float("nan") for t in ti
        ],
        "it_mw": [sum(pyo.value(h.power_electrical[t]) for h in halls) / MW for t in ti],
        "cooling_mw": [
            (pyo.value(site.crah.power_electrical[t]) + pyo.value(site.chiller.power_electrical[t])) / MW
            for t in ti
        ],
        "house_mw": [pyo.value(site.house.power_electrical[t]) / MW for t in ti],
        "halls_running": [round(sum(pyo.value(h.status[t]) for h in halls), 6) for t in ti],
    }
    if hasattr(site, "battery"):
        data["battery_charge_mw"] = [pyo.value(site.battery.power_charge[t]) / MW for t in ti]
        data["battery_discharge_mw"] = [pyo.value(site.battery.power_discharge[t]) / MW for t in ti]
        data["battery_soc"] = [pyo.value(site.battery.soc[t]) for t in ti]
    else:
        data["battery_charge_mw"] = [0.0] * len(ti)
        data["battery_discharge_mw"] = [0.0] * len(ti)
        data["battery_soc"] = [float("nan")] * len(ti)
    frame = pd.DataFrame(data, index=tb.datetime_index)
    frame.index.name = "timestamp"
    frame = frame.mask(frame.abs() < 1e-9, 0.0)
    frame["energy_price"] = price_series(load_tariff(TARIFF_PATH), tb.datetime_index).to_numpy()
    return frame


def summarize(cfg: dict, m, frame=None) -> dict:
    """Return one solved horizon's money and operations, for the sweep's summary.

    Args:
        cfg: The loaded inputs.
        m: A solved model.
        frame: Its :func:`results_frame`, if already made.

    Returns:
        ``objective`` (bill minus revenue), ``electricity_cost``, ``revenue``,
        ``hall_hours_off`` and the revenue they forfeit, peak import, capped
        hours, battery throughput, and the battery's capital cost per month.
    """
    frame = results_frame(m) if frame is None else frame
    report = m.costing.report_cost(m)
    dt_h = cfg["time"]["time_step_minutes"] / 60
    halls = cfg["halls"]["count"]
    hours = len(frame) * dt_h
    off = float((halls - frame["halls_running"]).sum() * dt_h)
    option = cfg["battery"]["options"].get(m.battery_name) or {"energy_mwh": 0.0}
    return {
        "objective": float(pyo.value(m.objective)),
        "electricity_cost": float(report.operating.electricity),
        "revenue": float(-report.operating.scalar),
        "hall_hours_off": off,
        "revenue_forfeit": off * cfg["revenue_per_hall_hour"],
        "peak_import_mw": float(frame["grid_import_mw"].max()),
        "capped_hours": float((frame["cap_mw"] < cfg["site"]["requested_mw"] - 1e-6).sum() * dt_h),
        "battery_mwh": float(option["energy_mwh"]),
        "battery_discharge_mwh": float(frame["battery_discharge_mw"].sum() * dt_h),
        "battery_capital_cost": option["energy_mwh"] * MW * cfg["battery"]["capital_cost_per_kwh"],
        "horizon_hours": hours,
    }


def screening_bound(cfg: dict, stamps, flexible_mw: float) -> float:
    """Upper bound on ``C_flex`` with no optimizer: shut whole halls, nothing else.

    With every hall on and no battery, the site's draw is known in closed form
    (:func:`hall_with_cooling_kw`). In each step where that draw is above the
    cap, shut the fewest halls that bring the site under it, and forfeit their
    revenue. That schedule is feasible for every battery size, so the
    optimized cost of flexibility can never exceed it. It ignores the energy and
    demand charges the shutdowns save, which only lowers the true cost further.

    Args:
        cfg: The loaded inputs.
        stamps: Step start times of the horizon.
        flexible_mw: F, MW.

    Returns:
        The bound, USD over the horizon.
    """
    dt_h = cfg["time"]["time_step_minutes"] / 60
    halls = cfg["halls"]
    caps = cap_series_kw(cfg, stamps, flexible_mw)
    util = utilization_profile(stamps, halls["utilization_mean"], halls["utilization_swing"])
    lost = 0.0
    for cap_kw, u in zip(caps, util):
        per_hall = hall_with_cooling_kw(cfg, u)
        over = halls["count"] * per_hall + house_with_cooling_kw(cfg) - cap_kw
        if over > 1e-6:
            lost += math.ceil(over / per_hall - 1e-9) * dt_h
    return lost * cfg["revenue_per_hall_hour"]


def value_of_speed(cfg: dict, rows: list[dict], *, k: float | None = None, revenue_scale: float = 1.0) -> list[dict]:
    """Turn the sweep's July solves into ``V(F)`` for each battery.

    The flexible connection energizes ``dm = min(k F, dm_max)`` months before
    firm service would. Each month gained earns the site's monthly margin at
    firm service (revenue minus bill at ``F = 0``, same battery), less the cost
    of flexibility in the share of months the cap binds, discounted monthly.
    The battery's overnight capital is paid up front, as in flex-pse#134:

        V(F) = sum_{m=1}^{dm} (margin - summer_share * C_flex) / (1+i)^(m/12) - CAPEX

    So a battery has a break-even acceleration, ``dm* ~ CAPEX / net``, and
    with no battery V is positive whenever the monthly net is.

    ``revenue_scale`` re-prices revenue without re-solving: valid as long as
    ``R`` stays well above the energy price, where the schedule does not depend
    on it (the halls are shut only when the cap forces it).

    Args:
        cfg: The loaded inputs.
        rows: Summary rows with ``flexible_mw``, ``battery``, ``revenue``,
            ``electricity_cost``, ``horizon_hours`` and ``battery_capital_cost``.
        k: Months of acceleration per flexible MW; defaults to the inputs'.
        revenue_scale: Multiplies R.

    Returns:
        One dict per row: ``months_gained``, ``c_flex`` (per month), ``v``.
    """
    sp = cfg["speed_to_power"]
    k = sp["months_per_flexible_mw"] if k is None else k
    i = sp["discount_rate"]
    hours_per_month = 730.0
    by_battery = {r["battery"]: r for r in rows if r["flexible_mw"] == 0}
    out = []
    for r in rows:
        base = by_battery.get(r["battery"])
        if base is None:
            continue
        j = r["electricity_cost"] - revenue_scale * r["revenue"]
        j0 = base["electricity_cost"] - revenue_scale * base["revenue"]
        c_flex = (j - j0) * hours_per_month / r["horizon_hours"]
        margin = -j0 * hours_per_month / base["horizon_hours"]
        net = margin - sp["summer_share"] * c_flex
        months = min(k * r["flexible_mw"], sp["max_acceleration_months"])
        v, mth, left = 0.0, 1, months
        while left > 1e-12:
            share = min(1.0, left)
            v += share * net / (1 + i) ** (mth / 12)
            left -= share
            mth += 1
        v -= r["battery_capital_cost"]
        out.append({**r, "months_gained": months, "c_flex": c_flex, "v": v})
    return out


# --------------------------------------------------------------------------
# The spec


def write_config(cfg: dict | None = None, path=None, *, flexible_mw: float = 30.0, battery: str = "40 MWh"):
    """Emit the reference case -- 30 MW flexible, 40 MWh battery, July -- as a spec.

    ``emit_model`` rebuilds what it wrote and warns with ``FlexEmitWarning``
    about anything the spec cannot express; that warning is an error here.

    Args:
        cfg: The loaded inputs; loaded if ``None``.
        path: Where to write; defaults to :data:`CONFIG_PATH`.
        flexible_mw: F of the case to emit.
        battery: Battery option of the case to emit.

    Returns:
        The emitted ``FlowsheetSpec``.
    """
    from flexcore.config.io import dump_spec
    from flexcore.exceptions import FlexEmitWarning

    cfg = cfg or load_inputs()
    path = Path(path or CONFIG_PATH)
    m = build_model(cfg, flexible_mw=flexible_mw, battery=battery)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexEmitWarning)
        spec = flexops.emit_model(m, relative_to=path.parent)
    dump_spec(spec, path)
    return spec


def build_from_config(path=None):
    """Build the model ``config.json`` describes, with ``flexops.build_model``."""
    return flexops.build_model(Path(path or CONFIG_PATH))


# --------------------------------------------------------------------------
# Study B: design for flex


def design_spec(cfg: dict, *, flexible_mw: float | None = None, halls: int | None = None):
    """Return the ``flexdesign`` study that sizes the battery over ten years.

    The base flowsheet is one 14-day horizon with a battery whose power follows
    its energy. Each planning year x representative month gets its own cap
    series and utilization (``changes``), because which days are weekdays, and
    so where the cap falls, depends on the dates.

    Args:
        cfg: The loaded inputs.
        flexible_mw: F; defaults to ``design.flexible_mw``.
        halls: Overrides the hall count (``1`` for the exact-solve check).

    Returns:
        A ``flexcore.config.design.DesignSpec``.
    """
    from flexcore.config.design import DesignSpec

    d = cfg["design"]
    flexible_mw = d["flexible_mw"] if flexible_mw is None else flexible_mw
    if halls is not None:
        cfg = {**cfg, "halls": {**cfg["halls"], "count": halls}}
    first_year = d["years"][0]["year"]
    base_start = f"{first_year}-{d['months'][0]:02d}-01"
    m = build_model(cfg, flexible_mw=flexible_mw, battery="none", start=base_start, days=d["days"], sizing=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = flexops.emit_model(m, relative_to=HERE)
    step = cfg["time"]["time_step_minutes"]
    changes = []
    for y in d["years"]:
        growth = d["utilization_growth"].get(str(y["year"]), 0.0)
        for month in d["months"]:
            stamps = time_stamps(f"{y['year']}-{month:02d}-01", d["days"], step)
            caps = cap_series_kw(cfg, stamps, flexible_mw)
            util = utilization_profile(stamps, cfg["halls"]["utilization_mean"] + growth, cfg["halls"]["utilization_swing"])
            changes.append({
                "element": "site.grid", "years": [y["year"]], "months": [month],
                "values": {"construction_options": {"max_import": [{"value": c, "units": "kW"} for c in caps]}},
            })
            changes.append({
                "element": "site.hall", "years": [y["year"]], "months": [month],
                "values": {"construction_options": {"utilization": util}},
            })
    b = cfg["battery"]
    return DesignSpec(
        schema_version="1.0.0",
        name="datacenter_flex_design",
        base=base,
        years=d["years"],
        months=[{"month": mo, "weight": 12 / len(d["months"]), "days": d["days"]} for mo in d["months"]],
        changes=changes,
        capacities=[{
            "name": "battery_energy",
            "variable": "site.battery.energy_capacity",
            "capital_cost": b["capital_cost_per_kwh"],
            "lifetime_years": b["lifetime_years"],
            "lower": 1.0,
            "upper": d["battery_upper_mwh"] * MW,
        }],
    )


def build_design(cfg: dict, **kwargs):
    """Build the merged design model for :func:`design_spec`."""
    from flexdesign import build_design_model

    return build_design_model(design_spec(cfg, **kwargs))


DESIGN_PATH = HERE / "public" / "datacenter_flex" / "design.parquet"


def write_design_results(cfg: dict | None = None, path=None):
    """Solve Study B and write its results for the WebAssembly page.

    One row per horizon (planning year x representative month), each carrying
    the study-level results too: the battery size, its capital, the annualized
    costs, and how the solve went. The page reads this beside the sweep.

    Args:
        cfg: The loaded inputs; loaded if ``None``.
        path: Where to write; defaults to :data:`DESIGN_PATH`.

    Returns:
        The table written.
    """
    import time

    import pandas as pd
    from flexdesign import design_results

    cfg = cfg or load_inputs()
    dm = build_design(cfg)
    started = time.perf_counter()
    solve_model(dm)
    wall = time.perf_counter() - started
    res = design_results(dm)
    size = res.capacities["battery_energy"]
    weights = {mo: 12 / len(cfg["design"]["months"]) for mo in cfg["design"]["months"]}
    rows = [
        {
            "year": year,
            "month": month,
            "weight_months": weights[month],
            "operating_cost": float(cost),
            "battery_mwh": size.size / MW,
            "battery_mw": size.size / MW / cfg["design"]["battery_duration_hours"],
            "battery_capital_cost": size.capital_cost,
            "annualized_capital_cost": res.annualized_capital_cost,
            "annualized_operating_cost": res.annualized_operating_cost,
            "flexible_mw": cfg["design"]["flexible_mw"],
            "study_years": res.study_years,
            "wall_seconds": round(wall, 1),
            "relaxation_gap": float(getattr(dm.solve_report, "gap", None) or 0.0),
            "solver": SOLVER,
        }
        for (year, month), cost in sorted(res.operating_cost_by_horizon.items())
    ]
    frame = pd.DataFrame(rows)
    path = Path(path or DESIGN_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    import duckdb

    duckdb.from_df(frame).write_parquet(str(path), compression="zstd")
    return frame


if __name__ == "__main__":
    import sys

    config = load_inputs()
    if "--design" in sys.argv:
        table = write_design_results(config)
        print(f"wrote {DESIGN_PATH.relative_to(HERE)}: battery {table['battery_mwh'].iloc[0]:.0f} MWh, "
              f"solved in {table['wall_seconds'].iloc[0]:.0f} s")
        raise SystemExit
    write_config(config)
    print(f"wrote {CONFIG_PATH.name}")
    print(f"site peak draw, every hall on: {site_peak_kw(config) / MW:.1f} MW "
          f"(requested {config['site']['requested_mw']:.0f} MW)")
