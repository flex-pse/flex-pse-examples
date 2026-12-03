# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo", "pandas", "numpy", "matplotlib", "duckdb"]
# ///
"""Data center flexibility: the WebAssembly page.

Runs in the browser, so it can only import what Pyodide has -- no pyomo, no
flexops, no sibling `model`. Everything here is DuckDB + matplotlib over the
Parquet files `tools/sweep.py` and `model.py --design` committed under
`public/`. See CONTRIBUTING.md.
"""

import marimo

__generated_with = "0.24.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import duckdb
    import marimo as mo
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    import numpy as np
    import pandas as pd

    # `notebook_location()` is a path locally and a URL in the browser. The name
    # is doubled because every example's `public/` merges into one directory.
    EXAMPLE = "datacenter_flex"
    DATA = f"{mo.notebook_location()}/public/{EXAMPLE}"
    return DATA, EXAMPLE, duckdb, mdates, mo, np, pd, plt


@app.cell
def _():
    BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
    INK, MUTED, GRID, AXIS = "#0b0b0b", "#898781", "#e1e0d9", "#c3c2b7"
    SURFACE, PEAK = "#fcfcfb", "#f0efec"
    BATTERY_COLOR = {"none": ORANGE, "40 MWh": "#7fb0e8", "100 MWh": BLUE}

    def style(ax, ylabel=""):
        ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
        ax.set_facecolor(SURFACE)
        ax.grid(True, axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(AXIS)
        ax.tick_params(colors=MUTED, labelsize=8)
        return ax

    return AQUA, BATTERY_COLOR, BLUE, INK, MUTED, ORANGE, PEAK, SURFACE, style


@app.cell
def _(mo):
    mo.md(r"""
    # Data center flexibility

    **Is it worth connecting a data center sooner if the grid can limit it?**

    A developer asks the utility for 100 MW of power. The utility says the full
    100 MW needs a transmission upgrade that takes years. A *flexible connection*
    gets the site power sooner, but the utility can cap how much the site draws
    during a few hours of the day.

    The cap works like this. Most of the time the site can draw 100 MW. On summer
    weekday evenings, from 16:00 to 21:00, it can draw only `100 − F` MW. The
    number **F** is the flexible part of the request: the part the site agrees to
    go without when the cap applies.

    The site has four data halls. Each hall can be switched off. Cooling follows
    the heat the halls give off, and the site may also have a battery. A hall that
    is running earns compute revenue, so switching one off costs money. The
    battery is one way to avoid switching halls off. We simulated July, the month
    when the cap applies, in 15-minute steps. We tried F from 0 to 40 MW and three
    battery sizes.
    """)
    return


@app.cell
def _(DATA, mo):
    # Rendered offline from diagram.py by tools/render_diagrams.py.
    mo.image(src=f"{DATA}/flowsheet.svg", alt="Process flow diagram of the data center")
    return


@app.cell
def _(EXAMPLE, mo):
    _repo = f"https://github.com/flex-pse/flex-pse-examples/tree/main/examples/{EXAMPLE}"
    mo.callout(
        mo.md(
            f"""
    These are **precomputed** results. The optimization model needs a solver that
    does not run in a browser, so we solved every case ahead of time. The model
    and the notebook that solves it are in [the repo]({_repo}). The cap, the
    electricity prices and the revenue are **made-up numbers**. Real grid limits
    are not public.
    """
        ),
        kind="info",
    )
    return


@app.cell
def _(DATA, duckdb, mo):
    try:
        summary = duckdb.sql(
            f"SELECT * FROM read_parquet('{DATA}/summary.parquet') ORDER BY sweep_id"
        ).df()
        provenance = (
            duckdb.sql(f"SELECT key, value FROM read_parquet('{DATA}/provenance.parquet')")
            .df()
            .set_index("key")["value"]
        )
        design = duckdb.sql(f"SELECT * FROM read_parquet('{DATA}/design.parquet')").df()
        load_error = None
    except Exception as exc:
        summary, provenance, design, load_error = None, None, None, exc

    mo.stop(
        load_error is not None,
        mo.callout(
            mo.md(f"**Couldn't load the results** from `{DATA}`.\n\n```\n{load_error}\n```"),
            kind="danger",
        ),
    )
    return design, provenance, summary


@app.cell
def _(summary):
    # Cost of flexibility per July: the objective at F minus the objective at
    # F = 0 with the same battery. F = 0 is firm service, so no extra solve.
    _base = summary[summary.flexible_mw == 0].set_index("battery")["objective"]
    flex = summary.assign(
        c_flex=summary["objective"] - summary["battery"].map(_base),
    ).sort_values(["battery", "flexible_mw"])
    BATTERIES = list(dict.fromkeys(summary.sort_values("battery_mwh")["battery"]))
    return BATTERIES, flex


@app.cell
def _(mo):
    mo.md(r"""
    ## What the cap costs in July
    """)
    return


@app.cell
def _(BATTERIES, BATTERY_COLOR, INK, MUTED, SURFACE, flex, plt, style):
    def _plot():
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        fig.patch.set_facecolor(SURFACE)
        style(ax, "Cost of flexibility in July ($k)")
        for b in BATTERIES:
            g = flex[flex.battery == b]
            ax.plot(g["flexible_mw"], g["c_flex"] / 1e3, color=BATTERY_COLOR[b], lw=2,
                    marker="o", ms=6, mec=SURFACE, mew=2)
            last = g.iloc[-1]
            ax.annotate(f"battery {b}", (last["flexible_mw"], last["c_flex"] / 1e3),
                        xytext=(8, 0), textcoords="offset points", va="center",
                        color=INK, fontsize=9)
        g = flex[flex.battery == BATTERIES[0]]
        ax.plot(g["flexible_mw"], g["screening_bound"] / 1e3, color=MUTED, lw=1, ls=":")
        ax.text(0.02, 0.96, "dotted: upper bound -- shut whole data halls,\nno battery, no optimizer",
                transform=ax.transAxes, va="top", ha="left", color=MUTED, fontsize=8)
        ax.set_xlabel("Flexible capacity F (MW)", color=MUTED, fontsize=9)
        ax.set_xlim(-1, flex["flexible_mw"].max() * 1.3)
        return fig

    _plot()
    return


@app.cell
def _(flex, mo):
    _row = flex[(flex.flexible_mw == 30) & (flex.battery == "none")]
    _bat = flex[(flex.flexible_mw == 30) & (flex.battery != "none")]
    _off = float(_row["hall_hours_off"].iloc[0]) if len(_row) else float("nan")
    _off_b = ", ".join(
        f"{r.hall_hours_off:.0f} with {r.battery}" for r in _bat.itertuples()
    )
    mo.md(f"""
    A *data-hall-hour* is one hall running for one hour. At F = 30 MW with no
    battery, the cap switches off **{_off:.0f} data-hall-hours** in July
    ({_off_b}). Switching halls off also saves electricity and demand charges, so
    the true cost is lower than the lost revenue. That is why the curve sits
    under the dotted line.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Is the speed worth it?

    Each flexible MW is assumed to bring the energization date forward by **k
    months**. The page caps that gain at 36 months. No public source gives a value
    for k, so you set it with the slider. Each month gained earns the site's
    profit from running at full power. The summer months lose money because of
    the cap. Those summer months are about a third of the year, so the page
    counts them that way. A battery costs money up front. Its benefit has to pay
    that cost back through the months it helps us gain.
    """)
    return


@app.cell
def _(mo):
    k = mo.ui.slider(0.0, 0.3, step=0.01, value=0.1, label="k, months gained per flexible MW",
                     show_value=True)
    revenue_per_facility_hour = mo.ui.slider(
        20000, 40000, step=1000, value=20000,
        label="Revenue, $ per facility-hour (all halls running)", show_value=True,
    )
    mo.vstack([k, revenue_per_facility_hour])
    return k, revenue_per_facility_hour


@app.cell
def _(flex, pd):
    # The same arithmetic as model.value_of_speed, in pandas. Revenue can be
    # rescaled without re-solving while it stays far above the energy price:
    # the halls are then shut only when the cap forces it.
    DISCOUNT = 0.08
    MAX_MONTHS = 36.0
    SUMMER_SHARE = 4 / 12
    HOURS_PER_MONTH = 730.0
    # shortcut: hall count and modeled revenue typed in from inputs.json, not read from the data, upgrade when the page exports them
    HALLS = 4
    MODELED_USD_PER_HALL_HOUR = 20000.0

    def revenue_scale_for(usd_per_facility_hour):
        # The sliders speak in whole-facility dollars; the model prices each hall.
        return usd_per_facility_hour / HALLS / MODELED_USD_PER_HALL_HOUR

    def value_of_speed(k, scale):
        base = flex[flex.flexible_mw == 0].set_index("battery")
        rows = []
        for r in flex.itertuples():
            b = base.loc[r.battery]
            j = r.electricity_cost - scale * r.revenue
            j0 = b.electricity_cost - scale * b.revenue
            c_flex = (j - j0) * HOURS_PER_MONTH / r.horizon_hours
            net = -j0 * HOURS_PER_MONTH / b.horizon_hours - SUMMER_SHARE * c_flex
            months = min(k * r.flexible_mw, MAX_MONTHS)
            v, m, left = 0.0, 1, months
            while left > 1e-12:
                share = min(1.0, left)
                v += share * net / (1 + DISCOUNT) ** (m / 12)
                left -= share
                m += 1
            rows.append({"battery": r.battery, "flexible_mw": r.flexible_mw,
                         "months": months, "v": v - r.battery_capital_cost})
        return pd.DataFrame(rows)

    return revenue_scale_for, value_of_speed


@app.cell
def _(
    BATTERIES,
    BATTERY_COLOR,
    INK,
    MUTED,
    SURFACE,
    k,
    plt,
    revenue_per_facility_hour,
    revenue_scale_for,
    style,
    value_of_speed,
):
    def _plot():
        v = value_of_speed(k.value, revenue_scale_for(revenue_per_facility_hour.value))
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        fig.patch.set_facecolor(SURFACE)
        style(ax, "Value of energizing sooner ($M, discounted)")
        ends = []
        for b in BATTERIES:
            g = v[v.battery == b].sort_values("flexible_mw")
            ax.plot(g["flexible_mw"], g["v"] / 1e6, color=BATTERY_COLOR[b], lw=2,
                    marker="o", ms=6, mec=SURFACE, mew=2)
            ends.append((float(g["v"].iloc[-1]) / 1e6, float(g["flexible_mw"].iloc[-1]), b))
        # End labels, spread apart where the lines finish close together.
        lo, hi = ax.get_ylim()
        gap = 0.06 * (hi - lo)
        placed = []
        for y, x, b in sorted(ends):
            y_label = max(y, placed[-1] + gap) if placed else y
            placed.append(y_label)
            ax.annotate(f"battery {b}", (x, y), xytext=(x + 1.2, y_label), va="center",
                        color=INK, fontsize=9,
                        arrowprops={"arrowstyle": "-", "color": MUTED, "lw": 0.6})
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xlabel("Flexible capacity F (MW)   ·   months gained = k × F", color=MUTED, fontsize=9)
        ax.set_xlim(-1, v["flexible_mw"].max() * 1.3)
        return fig

    _plot()
    return


@app.cell
def _(BATTERIES, mo):
    flexible_mw_choice = mo.ui.dropdown(["10", "20", "30", "40"], value="30", label="F (MW)")
    battery_choice = mo.ui.dropdown(BATTERIES, value=BATTERIES[0], label="Battery")
    mo.md(f"""
    ### Break-even acceleration

    Does connecting sooner pay off at all? Pick a flexible size and a battery.
    The chart then shows the value **V** for every combination of k and revenue.
    V is the discounted value in $ millions. The white line marks where V is
    zero. Above that line, connecting sooner pays off.

    {flexible_mw_choice} {battery_choice}
    """)
    return battery_choice, flexible_mw_choice


@app.cell
def _(
    MUTED,
    SURFACE,
    battery_choice,
    flexible_mw_choice,
    np,
    plt,
    revenue_scale_for,
    value_of_speed,
):
    def _plot():
        k_values = np.linspace(0.0, 0.3, 31)
        revenue_per_facility_hour_values = np.linspace(20000, 40000, 21)
        value_grid_usd_m = np.zeros((len(revenue_per_facility_hour_values), len(k_values)))
        for row_index, revenue_value in enumerate(revenue_per_facility_hour_values):
            for col_index, k_value in enumerate(k_values):
                value_table = value_of_speed(k_value, revenue_scale_for(revenue_value))
                matching_row = value_table[
                    (value_table.flexible_mw == float(flexible_mw_choice.value))
                    & (value_table.battery == battery_choice.value)
                ]
                value_grid_usd_m[row_index, col_index] = float(matching_row["v"].iloc[0]) / 1e6
        revenue_thousands = revenue_per_facility_hour_values / 1000
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        fig.patch.set_facecolor(SURFACE)
        color_limit = float(np.nanmax(np.abs(value_grid_usd_m))) or 1.0
        color_mesh = ax.pcolormesh(k_values, revenue_thousands, value_grid_usd_m, cmap="RdBu",
                                   vmin=-color_limit, vmax=color_limit, shading="auto")
        ax.contour(k_values, revenue_thousands, value_grid_usd_m, levels=[0], colors="white", linewidths=2)
        fig.colorbar(color_mesh, ax=ax, label="V ($M)")
        ax.set_xlabel("k, months gained per flexible MW", color=MUTED, fontsize=9)
        ax.set_ylabel("Revenue ($k per facility-hour)", color=MUTED, fontsize=9)
        ax.tick_params(colors=MUTED, labelsize=8)
        return fig

    _plot()
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Living under the cap

    Three days in July, Monday to Wednesday. Pick a case.
    """)
    return


@app.cell
def _(BATTERIES, flex, mo):
    show_f = mo.ui.dropdown([f"{f:g}" for f in sorted(flex.flexible_mw.unique())], value="30",
                            label="F (MW)")
    show_b = mo.ui.dropdown(BATTERIES, value=BATTERIES[1] if len(BATTERIES) > 1 else BATTERIES[0],
                            label="Battery")
    mo.hstack([show_f, show_b], justify="start")
    return show_b, show_f


@app.cell
def _(DATA, duckdb, flex, show_b, show_f):
    _sid = flex[(flex.flexible_mw == float(show_f.value)) & (flex.battery == show_b.value)]["sweep_id"].iloc[0]
    series = duckdb.sql(
        f"SELECT * FROM read_parquet('{DATA}/series.parquet') WHERE sweep_id = '{_sid}' ORDER BY timestamp"
    ).df()
    return (series,)


@app.cell
def _(AQUA, BLUE, MUTED, ORANGE, PEAK, SURFACE, mdates, plt, series, style):
    def _plot(frame):
        fig, axes = plt.subplots(3, 1, figsize=(8, 6.4), sharex=True, layout="constrained",
                                 height_ratios=[2, 1, 1])
        fig.patch.set_facecolor(SURFACE)
        ts = frame["timestamp"]
        capped = frame["cap_mw"] < frame["cap_mw"].max() - 1e-6
        for ax in axes:
            ax.fill_between(ts, 0, 1, where=capped, transform=ax.get_xaxis_transform(),
                            color=PEAK, step="post", lw=0)
        style(axes[0], "MW")
        axes[0].step(ts, frame["cap_mw"], where="post", color=MUTED, lw=1, ls="--", label="cap")
        axes[0].step(ts, frame["grid_import_mw"], where="post", color=BLUE, lw=1.8, label="grid import")
        axes[0].step(ts, frame["it_mw"], where="post", color=ORANGE, lw=1.2, label="IT draw")
        axes[0].set_ylim(0, None)
        axes[0].legend(frameon=False, fontsize=8, labelcolor=MUTED, ncols=3, loc="lower left")
        style(axes[1], "data halls on")
        axes[1].step(ts, frame["halls_running"], where="post", color=ORANGE, lw=1.8)
        axes[1].set_ylim(-0.2, 4.4)
        style(axes[2], "battery SOC")
        axes[2].plot(ts, frame["battery_soc"], color=AQUA, lw=1.8)
        axes[2].set_ylim(0, 1)
        axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%a %H:%M"))
        return fig

    _plot(series)
    return


@app.cell
def _(design, mo):
    design_row = design.iloc[0]
    mo.md(f"""
    ## Designing for flex

    Suppose the flexible connection is permanent. Then the question changes. How
    big should the battery be so the site does not have to switch halls off under
    the cap?

    We sized the battery over ten years. The study models two planning years,
    2027 and 2032, and each one stands for five years. In each year it looks at
    four representative 14-day periods: January, April, July and October. Each
    period counts for three months.

    For a site with **{design_row.flexible_mw:.0f} MW** of flexibility, the study
    recommends a **{design_row.battery_mwh:.0f} MWh** battery. That is {design_row.battery_mw:.0f} MW for four hours. It costs $ {design_row.battery_capital_cost / 1e6:.1f} M upfront, or **${design_row.annualized_capital_cost / 1e6:.1f}M a year** spread over its life.
    The solver took {design_row.wall_seconds:.0f} s.

    Only the July period falls in the capped months, so July is where the battery
    earns its keep.

    This does not contradict the value-of-speed chart, where a battery never pays.
    That chart assumes the cap ends once firm service arrives, so a battery only
    softens a few capped months. Here the cap returns every summer for ten years.
    Over that time, the shutdowns the battery prevents add up to more than the
    battery costs.
    """)
    return


@app.cell
def _(design, flex, mo, provenance):
    _cols = ["label", "flexible_mw", "battery", "c_flex", "hall_hours_off", "revenue_forfeit",
             "electricity_cost", "screening_bound", "wall_seconds"]
    _design = design[["year", "month", "weight_months", "operating_cost"]]
    mo.accordion({
        "Every case": mo.ui.table(
            flex[_cols].round(1).rename(columns={"hall_hours_off": "data_hall_hours_off"}),
            selection=None, page_size=15,
        ),
        "Design horizons": mo.ui.table(_design.round(1), selection=None),
        "Provenance": mo.ui.table(provenance.reset_index(), selection=None),
    })
    return


if __name__ == "__main__":
    app.run()
