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

    **Is it worth energizing a data center sooner if it has to live under a grid cap?**

    A developer asks for 100 MW. Firm service at that level waits on a
    transmission upgrade. A *flexible connection* energizes the site sooner,
    in exchange for a cap: on summer weekday evenings (16:00 to 21:00) the site
    may draw only `100 − F` MW, where **F** is the flexible part of the request.

    The site has four data halls that can each be switched off, cooling that
    follows the heat they release, and optionally a battery. Every hour a data hall
    runs earns compute revenue, so a shutdown forfeits it; the battery is the
    alternative. We solved July (the binding month) at 15-minute steps for
    F from 0 to 40 MW and three battery sizes.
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
    These are **precomputed** results. The model needs Pyomo and a MILP solver,
    which don't run in a browser, so every case was solved ahead of time. The
    model and a notebook that solves it live in [the repo]({_repo}). The cap,
    tariff and revenue are **illustrative**: real day-ahead limits aren't public.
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
    At F = 30 MW and no battery, the cap forces **{_off:.0f} data-hall-hours** off in
    July ({_off_b}). The cost also nets out the energy and demand charges those
    hours no longer pay, which is why it sits under the dotted bound.
    """)
    return


@app.cell
def _(mo):
    mo.md(r"""
    ## Is the speed worth it?

    Each flexible MW is assumed to bring energization forward by **k months**,
    up to a ceiling; no public source gives that number, so it's yours to set.
    A month gained earns the firm site's monthly margin, and the summer months
    (a third of them) lose the cost of flexibility. A battery's capital is paid
    up front, so it has to be earned back by the months it helps gain.
    """)
    return


@app.cell
def _(mo):
    k = mo.ui.slider(0.0, 0.3, step=0.01, value=0.1, label="k, months gained per flexible MW",
                     show_value=True)
    revenue_scale = mo.ui.slider(0.1, 2.0, step=0.05, value=1.0,
                                 label="Revenue, × the modeled $20,000 per data-hall-hour",
                                 show_value=True)
    mo.vstack([k, revenue_scale])
    return k, revenue_scale


@app.cell
def _(flex, pd):
    # The same arithmetic as model.value_of_speed, in pandas. Revenue can be
    # rescaled without re-solving while it stays far above the energy price:
    # the halls are then shut only when the cap forces it.
    DISCOUNT = 0.08
    MAX_MONTHS = 36.0
    SUMMER_SHARE = 4 / 12
    HOURS_PER_MONTH = 730.0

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

    return (value_of_speed,)


@app.cell
def _(BATTERIES, BATTERY_COLOR, INK, MUTED, SURFACE, k, plt, revenue_scale, style, value_of_speed):
    def _plot():
        v = value_of_speed(k.value, revenue_scale.value)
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
    pick_f = mo.ui.dropdown(["10", "20", "30", "40"], value="30", label="F (MW)")
    pick_b = mo.ui.dropdown(BATTERIES, value=BATTERIES[0], label="Battery")
    mo.md(f"""
    ### Break-even acceleration

    Where is energizing sooner worth it at all? Value at {pick_f} and {pick_b},
    over every k and revenue level. Above the white line it pays.
    """)
    return pick_b, pick_f


@app.cell
def _(MUTED, SURFACE, np, pick_b, pick_f, plt, value_of_speed):
    def _plot():
        ks = np.linspace(0.0, 0.3, 31)
        scales = np.linspace(0.1, 2.0, 39)
        grid = np.zeros((len(scales), len(ks)))
        for i, s in enumerate(scales):
            for j, kk in enumerate(ks):
                v = value_of_speed(kk, s)
                row = v[(v.flexible_mw == float(pick_f.value)) & (v.battery == pick_b.value)]
                grid[i, j] = float(row["v"].iloc[0]) / 1e6
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        fig.patch.set_facecolor(SURFACE)
        lim = float(np.nanmax(np.abs(grid))) or 1.0
        mesh = ax.pcolormesh(ks, scales * 20, grid, cmap="RdBu", vmin=-lim, vmax=lim, shading="auto")
        ax.contour(ks, scales * 20, grid, levels=[0], colors="white", linewidths=2)
        fig.colorbar(mesh, ax=ax, label="V ($M)")
        ax.set_xlabel("k, months gained per flexible MW", color=MUTED, fontsize=9)
        ax.set_ylabel("Revenue ($k per data-hall-hour)", color=MUTED, fontsize=9)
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
    _d = design.iloc[0]
    mo.md(f"""
    ## Designing for flex

    Sized over ten years -- 2027 and 2032, each standing for five, with four
    representative 14-day intervals a year -- a site taking
    **{_d.flexible_mw:.0f} MW** of flexibility buys a
    **{_d.battery_mwh:.0f} MWh** battery ({_d.battery_mw:.0f} MW for four hours):
    **${_d.battery_capital_cost / 1e6:.1f}M** up front, ${_d.annualized_capital_cost / 1e6:.1f}M a
    year annualized. The cap binds only in July's intervals, so July carries the
    whole case for it. Solved by relax-and-fix in {_d.wall_seconds:.0f} s.

    That isn't at odds with the value-of-speed chart, where a battery never pays.
    There, the cap lifts once firm service arrives, so a battery only softens a
    few capped months. Here the cap stays every summer for ten years -- a
    permanent flexible connection -- and the shutdowns it would force add up to
    more than the battery costs.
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
