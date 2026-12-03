"""Spec extensions for the data center flexibility model.

Everything :mod:`model` builds that has no element kind of its own lives here,
as an ``@flexops.extension``. Calling one records it on the model, so
``flexops.emit_model`` writes it into ``config.json`` as an ``extension``
element naming ``flex_pse_examples.examples.datacenter_flex.extensions:<fn>``,
and ``flexops.build_model`` re-runs it on rebuild. They live in their own module
because a spec has to name a module that imports the same way everywhere, and
``model`` is imported under a different name by every caller.
"""

import flexops
import pyomo.environ as pyo
from pyomo.environ import units as pyunits


def _members(model, path: str) -> list:
    """Return the block(s) at ``path``: every member of an indexed block, or one."""
    component = model.find_component(path)
    if component is None:
        raise ValueError(f"no component at {path!r}")
    return list(component.values()) if component.is_indexed() else [component]


@flexops.extension
def cooling_loads(model, *, plant: str, servers: list[str], air: str, liquid: str):
    """Send every server's heat to the cooling unit that removes it.

    ``Server`` and ``SpaceCooling`` do not reference each other (flex-pse's data
    center page): a flowsheet ties them by setting each cooling unit's
    ``cooling_load`` input. Air-side heat -- the halls' ``air_heat`` and all of
    the always-on house load -- goes to the CRAHs, and liquid-loop heat to the
    chiller plant. A hall that is off releases no heat, so its share of the
    cooling draw drops with it.

    Args:
        model: The model.
        plant: Path of the PlantBlock that holds the units, e.g. ``"site"``.
        servers: Paths, relative to ``plant``, of the (possibly indexed)
            ``Server`` blocks whose heat is removed.
        air: Path of the ``SpaceCooling`` that takes air-side heat.
        liquid: Path of the ``SpaceCooling`` that takes liquid-loop heat.
    """
    site = model.find_component(plant)
    members = [s for path in servers for s in _members(model, f"{plant}.{path}")]
    crah = site.find_component(air)
    chiller = site.find_component(liquid)
    tb = model.time_block

    @site.Constraint(tb.time_index, doc="CRAH load = the servers' air-side heat.")
    def air_cooling_load(b, t):
        return crah.cooling_load[t] == sum(s.air_heat[t] for s in members)

    @site.Constraint(tb.time_index, doc="Chiller load = the servers' liquid-loop heat.")
    def liquid_cooling_load(b, t):
        return chiller.cooling_load[t] == sum(s.liquid_heat[t] for s in members)


@flexops.extension
def compute_revenue(model, *, plant: str, halls: str, revenue_per_hour: float):
    """Credit ``revenue_per_hour`` for every hour each hall runs.

    The stand-in for a ``Product`` priced per hour of service, which needs a
    dimensionless service stream flex-pse does not have yet (flex-pse#134).
    ``halls_running[t]`` sums the halls' ``status`` binaries, and
    ``FlexCosting.register_scalar_cost`` bills it at a negative price, so the
    operating cost becomes energy cost minus revenue:
    ``-R * sum_t halls_running[t] * dt_h``. Nothing is earned while a hall is
    off, which is what makes a shutdown cost something.

    Args:
        model: The model.
        plant: Path of the PlantBlock, e.g. ``"site"``.
        halls: Path, relative to ``plant``, of the indexed ``Server`` block
            whose halls carry a ``status``.
        revenue_per_hour: R, USD per hall per hour of operation.
    """
    site = model.find_component(plant)
    members = _members(model, f"{plant}.{halls}")
    tb = model.time_block
    site.halls_running = pyo.Expression(
        tb.time_index,
        rule=lambda b, t: sum(h.status[t] for h in members),
        doc="Number of halls running in each step (relaxed: a fraction).",
    )
    model.costing.register_scalar_cost(
        "compute_revenue",
        site.halls_running,
        -float(revenue_per_hour),
        pyunits.dimensionless,
    )


@flexops.extension
def battery_duration(model, *, unit: str, hours: float):
    """Tie a battery's charge and discharge power to its energy capacity.

    ``BatteryModel``'s power limits are fixed bounds, so a design study that
    sizes ``energy_capacity`` alone would buy energy with unlimited power. This
    holds the power to ``energy_capacity / hours`` -- a fixed-duration battery --
    so sizing the energy sizes the power with it. Linear, since
    ``energy_capacity`` enters with a constant coefficient.

    Args:
        model: The model.
        unit: Path of the ``BatteryModel``, e.g. ``"site.battery"``.
        hours: Duration at rated power, e.g. ``4.0``.
    """
    battery = model.find_component(unit)
    tb = model.time_block
    per_hour = 1.0 / (float(hours) * pyunits.hr)

    @battery.Constraint(tb.time_index, doc="Charge power <= energy_capacity / hours.")
    def charge_duration_limit(b, t):
        return b.power_charge[t] <= pyunits.convert(
            b.energy_capacity * per_hour, b.power_charge.get_units()
        )

    @battery.Constraint(tb.time_index, doc="Discharge power <= energy_capacity / hours.")
    def discharge_duration_limit(b, t):
        return b.power_discharge[t] <= pyunits.convert(
            b.energy_capacity * per_hour, b.power_discharge.get_units()
        )
