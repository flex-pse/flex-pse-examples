"""Data center flexibility: builds and solves the model locally."""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import sys
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt

    try:
        here = Path(__file__).parent
    except NameError:  # pragma: no cover - interactive fallback
        here = Path.cwd()
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))

    import diagram
    import model

    from flex_pse_examples.diagrams import render as render_diagram

    return diagram, mo, model, plt, render_diagram


@app.cell
def _(mo):
    mo.md(r"""
    # Data center flexibility

    **Is energizing a data center sooner worth living under a grid cap? And how
    much battery should cover it?** (flex-pse#134)

    A developer asks for `P_req = 100 MW`. A *flexible connection* lets the site
    draw `P_req` most of the time but only `P_firm = P_req − F` during the grid's
    constrained hours. Here those are summer weekday evenings, 16:00 to 21:00:
    a **synthetic** cap, since real day-ahead limits aren't public.

    The plant uses flex-pse 0.4.0's data center units on one `PlantBlock`:

    - four data halls, each a `Server` with `unit_commitment.status`. Off means
      no draw and no heat;
    - an always-on house load (a constant-draw `Server`);
    - `SpaceCooling` CRAHs for air-side heat and a chiller for the liquid loop,
      tied to the servers' heat by the `cooling_loads` extension;
    - an optional `BatteryModel` and a `GridConnection` whose `max_import` is the
      cap series (`max_export = 0`).

    Compute revenue, `R` per data-hall-hour run, is a negative scalar cost on the data halls'
    status (`compute_revenue` extension). The objective is the tariff bill
    minus that revenue.
    """)
    return


@app.cell
def _(diagram, mo, render_diagram):
    # Edit NODES/EDGES in diagram.py, then run tools/render_diagrams.py so the
    # WebAssembly page's copy (public/<name>/flowsheet.svg) stays in step.
    mo.Html(render_diagram(diagram.NODES, diagram.EDGES))
    return


@app.cell
def _(mo, model):
    cfg = model.load_inputs()
    peak = model.site_peak_kw(cfg) / model.MW
    mo.md(f"""
    Every data hall on, at peak utilization, the site draws **{peak:.1f} MW**, under the
    {cfg['site']['requested_mw']:.0f} MW request. Revenue is
    **${cfg['revenue_per_hall_hour']:,.0f} per data-hall-hour**, far above the energy
    price, so a data hall is shut only when the cap leaves no other way.
    """)
    return (cfg,)


@app.cell
def _(mo):
    mo.md(r"""
    ## Study A: one case, 14 days

    `F = 30 MW` with no battery, then with the 40 MWh battery, each against the
    uncapped site (`F = 0`). Relax-and-fix on HiGHS, a few seconds each.
    """)
    return


@app.cell
def _(cfg, model):
    def run(flexible_mw, battery):
        m = model.build_model(cfg, flexible_mw=flexible_mw, battery=battery, days=14)
        model.solve_model(m)
        frame = model.results_frame(m)
        return m, frame, model.summarize(cfg, m, frame)

    cases = {(f, b): run(f, b) for f in (0.0, 30.0) for b in ("none", "40 MWh")}
    return (cases,)


@app.cell
def _(cases, cfg, mo, model):
    _rows = []
    for (_f, _b), (_m, _frame, _s) in cases.items():
        _c = _s["objective"] - cases[(0.0, _b)][2]["objective"]
        _bound = model.screening_bound(cfg, [ts.to_pydatetime() for ts in _frame.index], _f)
        _rows.append(
            f"| {_f:g} | {_b} | {_s['hall_hours_off']:.1f} | ${_c / 1e3:,.0f}k | ${_bound / 1e3:,.0f}k |"
        )
    mo.md(
        "| F (MW) | Battery | Data-hall-hours off | Cost of flexibility | Screening bound |\n"
        "| --- | --- | --- | --- | --- |\n" + "\n".join(_rows) + "\n\n"
        "The screening bound shuts whole data halls with no optimizer; the optimized "
        "cost can't exceed it."
    )
    return


@app.cell
def _(cases, plt):
    def _plot(frame):
        window = frame.loc["2026-07-06":"2026-07-08"]
        fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, layout="constrained")
        axes[0].step(window.index, window["cap_mw"], where="post", ls="--", color="grey", label="cap")
        axes[0].step(window.index, window["grid_import_mw"], where="post", label="grid import")
        axes[0].step(window.index, window["it_mw"], where="post", label="IT draw")
        axes[0].set_ylabel("MW")
        axes[0].legend(frameon=False, ncols=3, loc="lower left", bbox_to_anchor=(0, 1.0))
        axes[1].step(window.index, window["halls_running"], where="post", label="data halls on")
        axes[1].plot(window.index, 4 * window["battery_soc"], label="battery SOC × 4")
        axes[1].legend(frameon=False, ncols=2, loc="lower left", bbox_to_anchor=(0, 1.0))
        return fig

    _plot(cases[(30.0, "40 MWh")][1])
    return


@app.cell
def _(mo):
    mo.md(r"""
    The full sweep (every F from 0 to 40 MW, three batteries, all of July) is
    `python tools/sweep.py examples/datacenter_flex --jobs 3`; the browser page
    replays it and turns it into the value of energizing sooner.

    ## Study B: design for flex

    `flexdesign` sizes the battery over ten years: 2027 and 2032, each standing
    for five, with four representative 14-day intervals a year (January, April,
    July and October, three months each). The battery's power follows its energy
    at four hours (`battery_duration` extension). That's ~43k data-hall-status
    binaries in one model; relax-and-fix solves it in a couple of minutes.
    Run it below, or `python model.py --design` to write the page's copy.
    """)
    return


@app.cell
def _(mo):
    run_design = mo.ui.run_button(label="Size the battery (a couple of minutes)")
    run_design
    return (run_design,)


@app.cell
def _(cfg, mo, model, run_design):
    mo.stop(not run_design.value)
    from flexdesign import design_results

    dm = model.build_design(cfg)
    model.solve_model(dm)
    result = design_results(dm)
    size = result.capacities["battery_energy"]
    mo.md(f"""
    Battery: **{size.size / 1e3:.0f} MWh** ({size.size / 1e3 / cfg['design']['battery_duration_hours']:.0f} MW),
    ${size.capital_cost / 1e6:.1f}M up front, ${result.annualized_capital_cost / 1e6:.1f}M a year.
    """)
    return


if __name__ == "__main__":
    app.run()
